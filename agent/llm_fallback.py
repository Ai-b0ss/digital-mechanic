"""Cloud-first routing, with mandatory egress opt-in and local fallback."""
import threading,time,logging
from agent.llm_provider import EgressSafeLLMProvider, LLMUnavailableError, LLMTimeoutError, LLMCancelledError

class CloudWithLocalFallback(EgressSafeLLMProvider):
    def __init__(self,cloud_settings,local_settings,*,cloud_transport=None,local_transport=None,cloud_timeout=20.):
        super().__init__(cloud_settings,transport=cloud_transport,max_retries=0)
        self.local=EgressSafeLLMProvider(local_settings,transport=local_transport,max_retries=0)
        self._route_lock=threading.Lock()
        self._cloud_until=0.0
        self._cloud_timeout=float(cloud_timeout)
        self._cloud_busy=False
    def complete_with_tools(self,messages,tools,timeout_s,*,correlation_id,**kw):
        start=time.monotonic()
        b=getattr(self._tls,"binding",None)
        cancel=kw.get("cancel_event") or (b.cancel_event if b else None)
        deadline=kw.get("turn_deadline") or (b.turn_deadline if b else None)
        if cancel is not None and cancel.is_set():
            raise LLMCancelledError("Cancelled before routing",pre_dispatch=True)
        with self._route_lock:
            use_cloud=self._settings.dm_allow_external_manual_egress and not self._cloud_busy and start>=self._cloud_until
            if use_cloud:self._cloud_busy=True
        if use_cloud:
            try:
                return super().complete_with_tools(messages,tools,min(self._cloud_timeout,timeout_s),correlation_id=correlation_id,**kw)
            except (LLMUnavailableError,LLMTimeoutError) as e:
                if isinstance(e,LLMTimeoutError) and e.timeout_kind=="turn_deadline":raise
                if cancel is not None and cancel.is_set():raise LLMCancelledError("Cancelled before fallback")
                with self._route_lock:
                    self._cloud_until=max(self._cloud_until,time.monotonic()+(60 if getattr(e,"http_status",None)==429 else 20))
                logging.getLogger(__name__).warning("cloud_fallback reason=%s",e.error_code)
            finally:
                with self._route_lock:self._cloud_busy=False
        remain=timeout_s-(time.monotonic()-start)
        if deadline is not None:remain=min(remain,deadline-time.monotonic())
        if remain<=0:raise LLMTimeoutError("No time left for fallback",timeout_kind="turn_deadline")
        bind=dict(cancel_event=cancel,turn_deadline=deadline,ledger=kw.get("ledger") or (b.ledger if b else None),stage=kw.get("stage") or (b.stage if b else "answer_generation"),operation=kw.get("operation") or (b.operation if b else "complete_with_tools"))
        with self.local.bind_turn_context(**bind):
            return self.local.complete_with_tools(messages,tools,remain,correlation_id=correlation_id)
    def readiness_status(self,*,timeout_s=2.0):
        local=self.local.readiness_status(timeout_s=timeout_s)
        if local.get("ready"):
            return dict(local, routing="cloud_first_local_fallback")
        if not self._settings.dm_allow_external_manual_egress:
            return local
        return super().readiness_status(timeout_s=timeout_s)


def build_llm_provider(settings):
    """Optional cloud endpoint; never dispatch to it without egress clearance."""
    if not settings.dm_llm_cloud_base_url or not settings.dm_llm_cloud_model:
        return EgressSafeLLMProvider(settings=settings)
    cloud=settings.model_copy(update={"dm_llm_base_url":settings.dm_llm_cloud_base_url,"dm_llm_model":settings.dm_llm_cloud_model,"dm_llm_api_key":settings.dm_llm_cloud_api_key})
    return CloudWithLocalFallback(cloud,settings,cloud_timeout=settings.dm_llm_cloud_timeout_seconds)
