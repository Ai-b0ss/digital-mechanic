"""Workspace regressions driven against the actual HTML and JavaScript with controlled API responses."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from tests.test_web_assets import WEB_DIR, _run_node_module


class _WorkspaceHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.root: list[Any] = ["document", {}, []]
        self.stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node: list[Any] = [tag, dict(attrs), []]
        self.stack[-1][2].append(node)
        if tag not in {"meta", "link", "input", "img", "br", "hr"}:
            self.stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        if len(self.stack) > 1 and self.stack[-1][0] == tag:
            self.stack.pop()

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.stack[-1][2].append(data)


def _run_workspace(scenario: str) -> dict[str, Any]:
    html = _WorkspaceHTML()
    html.feed((WEB_DIR / "index.html").read_text(encoding="utf-8"))
    harness = Path(__file__).with_name("workspace_dom_fixture.mjs").read_text(encoding="utf-8")
    return _run_node_module(
        'import assert from "node:assert/strict";\n'
        f"const HTML_TREE = {json.dumps(html.root)};\n{harness}\n{scenario}\n"
        'console.log(JSON.stringify({passed: true}));'
    )


def test_diagnosis_requires_last_confirmed_vehicle_and_recording() -> None:
    _run_workspace("""
        await start();
        assert.equal(server.session_id, "A2");
        const releaseB = queued(({path}) => path.endsWith("/B/sessions"));
        const releaseC = queued(({path}) => path.endsWith("/C/sessions"));
        const confirmC = queued(({body}) => body?.session_id === "C2");
        change("vehicle-select", "B");
        change("vehicle-select", "C");
        assert.equal($("btn-diagnose").disabled, true);
        assert.equal($("chat-input").disabled, true);
        releaseC();
        await tick();
        assert.equal($("session-select").value, "C2");
        assert.equal($("btn-diagnose").disabled, true);
        click("btn-diagnose");
        assert.equal(byEndpoint("diagnose").length, 0);
        confirmC();
        await tick();
        releaseB();
        await tick();
        assert.equal($("meta-model").textContent, "Машина C");
        assert.equal($("session-select").value, "C2");
        assert.equal(byEndpoint("select").some(({body}) => body.vehicle_id === "B"), false);
        click("btn-diagnose");
        await tick();
        assert.deepEqual(byEndpoint("diagnose").at(-1).activePair, ["C", "C2"]);
        assert.equal(
          byEndpoint("diagnose").at(-1).headers["X-Context-Version"], String(server.context_version)
        );
    """)


def test_rapid_switches_serialize_context_writes_and_reject_mismatched_snapshot() -> None:
    _run_workspace("""
        await start();
        const first = queued(({body}) => body?.session_id === "B2");
        change("vehicle-select", "B");
        await tick();
        change("vehicle-select", "A");
        change("vehicle-select", "C");
        change("vehicle-select", "B");
        await tick();
        change("session-select", "B1");
        await tick();
        assert.deepEqual(byEndpoint("select").map(({body}) => body.session_id), ["A2", "B2"]);
        assert.equal($("btn-diagnose").disabled, true);
        first();
        await tick();
        assert.deepEqual(byEndpoint("select").map(({body}) => body.session_id), ["A2", "B2", "B1"]);
        assert.equal(server.session_id, "B1");
        assert.equal($("btn-diagnose").disabled, false);

        const wrong = queued(({body}) => body?.session_id === "A2");
        change("vehicle-select", "A");
        await tick();
        wrong(response(server));
        await tick();
        assert.equal($("session-select").value, "");
        assert.equal($("btn-diagnose").disabled, true);
        assert.equal($("chat-input").disabled, true);
        assert.match($("global-alert-text").textContent, /не подтвердил/);
        change("session-select", "A2");
        await tick();
        assert.equal($("btn-diagnose").disabled, false);

        const oldTurn = queued(({path}) => path.endsWith("/diagnose"));
        click("btn-diagnose");
        await tick();
        oldTurn(response({state: "NORMAL", context_version: server.context_version + 1,
          content: "Результат чужой записи"}));
        await tick();
        assert.equal($("btn-diagnose").disabled, true);
        assert.doesNotMatch($("chat-timeline").textContent, /Результат чужой записи/);
    """)


def test_recordings_network_failure_cannot_leave_previous_context_active() -> None:
    _run_workspace("""
        await start();
        const fail = queued(({path}) => path.endsWith("/B/sessions"));
        change("vehicle-select", "B");
        await tick();
        fail(response({message_ru: "Ошибка загрузки записей"}, 503));
        await tick();
        assert.equal($("session-select").textContent, "Ошибка");
        assert.match($("global-alert-text").textContent, /загрузки записей/);
        assert.equal($("btn-diagnose").disabled, true);
        assert.equal($("chat-input").disabled, true);
        change("vehicle-select", "C");
        await tick();
        assert.equal(server.session_id, "C2");
        assert.equal($("btn-diagnose").disabled, false);
        assert.equal($("global-alert").hidden, true);
    """)


def test_checklist_marks_follow_checks_after_reorder_and_restore() -> None:
    _run_workspace("""
        const {renderChatTimeline} = await import(JS_ROOT + "components/chat_panel.js");
        const {formatObservationForDraft, inspectionCheckId, loadScopedObservation,
          obsStoreKey, saveScopedObservation} = await import(JS_ROOT + "components/inspection_panel.js");
        const ref = (page) => ({document_id: "manual", manual: "Руководство", pdf_page: page});
        const a = {text: "Проверить метки", required_conditions: ["Холодный двигатель", "Стоянка"],
          references: [ref(8), ref(9)]};
        const b = {text: "Проверить давление", references: [ref(10)]};
        const equivalentA = {...a, required_conditions: [...a.required_conditions].reverse(),
          references: [...a.references].reverse()};
        const changedA = {...a, required_conditions: ["Прогретый двигатель"]};
        const changedSource = {...a, references: [ref(13)]};
        let state = {chatId: "chat", vehicleId: "A", sessionId: "A1", cv: 3,
          state: "DIAGNOSED_ANOMALY", diagnosis: {status: "anomaly"}, checkedSteps: {},
          obs: {outcome: "", note: ""}};
        let sent = "";
        const box = document.createElement("div");
        const render = (...answers) => renderChatTimeline(box, {...state,
          messages: answers.map((checks) => ({role: "assistant", context_version: 3,
            sections: {manual_checks: checks}}))}, {
          onToggleStep: (id, marked) => {state.checkedSteps[id] = marked;},
          onSendObservation: (message) => {sent = message;},
        });
        const checkboxes = () => box.findAll((node) =>
          node.tagName === "INPUT" && node.getAttribute("type") === "checkbox");

        render([a, b]);
        checkboxes()[0].checked = true;
        checkboxes()[0].dispatch("change");
        assert.deepEqual(Object.keys(state.checkedSteps), [inspectionCheckId(a)]);
        saveScopedObservation(sessionStorage, state);
        state = {...state, ...loadScopedObservation(sessionStorage, "chat", "A", "A1", 3)};
        render([a, b], [b, equivalentA, changedA, changedSource]);
        assert.deepEqual(checkboxes().map((box) => box.checked), [false, true, false, false]);
        box.find((node) => node.id === "btn-send-observation").dispatch("click");
        assert.equal(sent, "Выполненные проверки: 1) Проверить метки.");
        render([a, b], [b, changedA, changedSource]);
        assert.deepEqual(checkboxes().map((box) => box.checked), [false, false, false]);
        assert.equal(box.find((node) => node.id === "btn-send-observation").disabled, true);
        assert.equal(formatObservationForDraft({checks: [changedA], checkedSteps: state.checkedSteps}), "");

        sessionStorage.setItem(obsStoreKey("chat", "A", "A1", 3),
          JSON.stringify({checkedSteps: {0: true}, obs: {outcome: "", note: "Заметка"}}));
        const restored = loadScopedObservation(sessionStorage, "chat", "A", "A1", 3);
        assert.deepEqual(restored.checkedSteps, {});
        assert.equal(restored.obs.note, "Заметка");
    """)


def test_vehicle_without_recordings_clears_actions_and_preserves_history() -> None:
    _run_workspace("""
        await start();
        click("btn-diagnose");
        await tick();
        assert.match($("chat-timeline").textContent, /Диагноз A2/);
        change("vehicle-select", "EMPTY");
        await tick();
        assert.equal($("session-select").textContent, "Нет записей");
        assert.equal($("btn-diagnose").disabled, true);
        assert.equal($("btn-open-draft").disabled, true);
        assert.equal($("chat-input").disabled, true);
        assert.doesNotMatch($("chat-timeline").textContent, /Диагноз A2/);
        input("Вопрос");
        send();
        quick();
        click("btn-diagnose");
        await tick();
        assert.equal(byEndpoint("messages").length, 0);
        assert.equal(byEndpoint("diagnose").length, 1);
        assert.deepEqual(byEndpoint("select").map(({body}) => body.vehicle_id), ["A"]);
        assert.equal(sessionStorage.getItem("dm_empty_vehicle:chat"), "EMPTY");
        change("vehicle-select", "A");
        await tick();
        assert.match($("chat-timeline").textContent, /Диагноз A2/);
        assert.equal(sessionStorage.getItem("dm_empty_vehicle:chat"), null);
    """)
    _run_workspace("""
        server = {...server, vehicle_id: "A", session_id: "A2", context_version: 7, state: "NORMAL",
          messages: [{role: "assistant", content: "Диагноз A2"}]};
        sessionStorage.setItem("dm_empty_vehicle:chat", "EMPTY");
        await start();
        assert.equal($("vehicle-select").value, "EMPTY");
        assert.equal($("session-select").textContent, "Нет записей");
        assert.equal($("btn-diagnose").disabled, true);
        assert.equal($("chat-input").disabled, true);
        assert.doesNotMatch($("chat-timeline").textContent, /Диагноз A2/);
        assert.equal(byEndpoint("select").length, 0);
    """)


def test_restore_validates_recording_before_unlocking_actions() -> None:
    _run_workspace("""
        server = {...server, vehicle_id: "B", session_id: "B1", context_version: 7, state: "NORMAL",
          messages: [{role: "assistant", content: "Сохранённый диалог"}]};
        const release = queued(({path}) => path.endsWith("/B/sessions"));
        await start();
        assert.equal($("btn-diagnose").disabled, true);
        assert.equal($("chat-input").disabled, true);
        release();
        await tick();
        assert.equal($("session-select").value, "B1");
        assert.equal($("btn-diagnose").disabled, false);
        assert.match($("chat-timeline").textContent, /Сохранённый диалог/);
        assert.equal(byEndpoint("select").length, 0);
    """)
    _run_workspace("""
        server = {...server, vehicle_id: "B", session_id: "removed", context_version: 7, state: "NORMAL",
          messages: [{role: "assistant", content: "Диалог удалённой записи"}]};
        const release = queued(({body}) => body?.session_id === "B2");
        await start();
        assert.equal($("btn-diagnose").disabled, true);
        assert.doesNotMatch($("chat-timeline").textContent, /Диалог удалённой записи/);
        release();
        await tick();
        assert.equal(server.session_id, "B2");
        assert.equal($("btn-diagnose").disabled, false);
    """)


def test_quick_question_preserves_composer_text_on_success_and_failure() -> None:
    _run_workspace("""
        await start();
        const draft = " Мой набранный вопрос ";
        input(draft);
        quick();
        await tick();
        assert.match(byEndpoint("messages").at(-1).body.content, /Можно ли/);
        assert.equal($("chat-input").value, draft);
        failedMessage = true;
        quick();
        await tick();
        assert.equal($("chat-input").value, draft);
        input("");
        quick();
        await tick();
        assert.equal($("chat-input").value, "");
    """)


def test_network_error_is_in_shared_header_and_text_is_recoverable() -> None:
    _run_workspace("""
        await start();
        click("tab-chat");
        assert.equal($("app-shell").dataset.activeView, "chat");
        failedMessage = true;
        const draft = "  Мой вопрос, который нужно повторить  ";
        input(draft);
        send();
        await tick();
        assert.equal($("global-alert").hidden, false);
        assert.equal($("global-alert-text").textContent, "Нет связи с сервером.");
        assert.equal($("global-alert").getAttribute("role"), "alert");
        assert.equal($("global-alert").closest("header").classList.contains("topbar"), true);
        assert.equal($("panel-work").contains($("global-alert")), false);
        assert.equal($("chat-input").value, draft);
        click("btn-dismiss-alert");
        assert.equal($("global-alert").hidden, true);
    """)


def test_chat_message_limits_count_normalized_unicode_and_block_overflow() -> None:
    _run_workspace("""
        await start();
        for (const n of [3999, 4000]) {
          input("\u0085" + "🚙".repeat(n - 1) + "е\u0308" + "\u0085");
          assert.equal($("chat-count").textContent, n + " / 4000");
          assert.equal($("chat-length-error").textContent, "");
          assert.equal($("btn-send").disabled, false);
          send();
          await tick();
          assert.equal([...byEndpoint("messages").at(-1).body.content].length, n);
          assert.equal(byEndpoint("messages").at(-1).body.content.endsWith("ё"), true);
          assert.equal($("chat-count").textContent, "0 / 4000");
        }
        const excess = "а".repeat(4001);
        input(excess);
        assert.equal($("chat-count").textContent, "4001 / 4000");
        assert.equal($("chat-input").getAttribute("aria-invalid"), "true");
        assert.match($("chat-length-error").textContent, /4000 символов/);
        assert.equal($("btn-send").disabled, true);
        send();
        $("chat-input").dispatch("keydown", {key: "Enter"});
        await tick();
        assert.equal(byEndpoint("messages").length, 2);
        assert.equal($("chat-input").value, excess);
    """)
