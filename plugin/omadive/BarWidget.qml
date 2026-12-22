import QtQuick
import QtQuick.Layouts
import Quickshell
import Quickshell.Io
import Quickshell.Wayland
import qs.Commons as Commons
import qs.Ui as Ui

Ui.BarWidget {
    id: root
    moduleName: "webmatze.omadive"

    readonly property string cliCommand: (root.settings && root.settings.omadiveCommand) ? String(root.settings.omadiveCommand) : "omadive"
    readonly property real slotSize: (Commons.Style && Commons.Style.bar && Commons.Style.bar.iconSlot) ? Commons.Style.bar.iconSlot : 28
    readonly property real resolvedBarSize: root.barSize > 0 ? root.barSize : 28

    implicitWidth: root.vertical ? resolvedBarSize : slotSize
    implicitHeight: root.vertical ? slotSize : resolvedBarSize

    property bool active: false
    property string daemonState: "stopped"
    property string daemonMode: "ptt"
    property string activeProvider: ""
    property string resolvedProvider: ""
    property string resolvedStt: ""
    property string providerLabel: ""
    property bool everConnected: false
    property bool cliMissing: false
    property bool speakReplies: false
    property string detailText: "Omadive (click to start)"
    property string lastReply: ""
    property string lastAction: ""
    property string lastError: ""
    property string pendingTool: ""
    property string pendingReason: ""
    property string pendingConfirmationId: ""

    // Quick-settings popup state
    property bool popupOpen: false
    property string popupError: ""
    property var recentHistory: []
    property string historyBuffer: ""

    // Click-through visual target overlay state (Phase 2B)
    property bool overlayVisible: false
    property real overlayX: 0
    property real overlayY: 0
    property real overlayW: 0
    property real overlayH: 0
    property string overlayMonitor: ""
    property string overlayLabel: ""
    property string overlayKind: "click"

    // Native multi-line click-through OSD toast state (becomes interactive for Confirm dialogs)
    property bool osdVisible: false
    property string osdMessage: ""
    property string osdSubtitle: ""
    property string osdGlyph: "󰍬"
    property string osdKind: "info"
    property double osdExpiresAt: 0
    property double osdDurationSec: 30
    property double osdRemainingSec: 0

    readonly property bool osdIsConfirm: osdVisible && osdKind === "confirm"

    readonly property var hostScreen: (root.QsWindow && root.QsWindow.window && root.QsWindow.window.screen) ? root.QsWindow.window.screen : (root.screen ?? null)
    readonly property bool overlayMatchesScreen: !overlayMonitor || !hostScreen || !hostScreen.name || hostScreen.name === overlayMonitor
    readonly property bool isConfirming: daemonState === "confirming"

    // Omarchy shell theme-aware palette (adapts to dark & light themes via Commons.Color)
    readonly property color surfaceBg: (Commons.Color && Commons.Color.popups && Commons.Color.popups.background) ? Commons.Color.popups.background : "#f01e1e2e"
    readonly property color borderCol: (Commons.Color && Commons.Color.popups && Commons.Color.popups.border) ? Commons.Color.popups.border : "#45475a"
    readonly property color textPrimary: (Commons.Color && Commons.Color.popups && Commons.Color.popups.text) ? Commons.Color.popups.text : "#cdd6f4"
    readonly property color surfaceAlt: Qt.rgba(textPrimary.r, textPrimary.g, textPrimary.b, 0.08)
    readonly property color textMuted: Qt.rgba(textPrimary.r, textPrimary.g, textPrimary.b, 0.68)
    readonly property color accentCol: (Commons.Color && Commons.Color.accent) ? Commons.Color.accent : "#89b4fa"

    readonly property var providerOptions: [
        { id: "omarchy", label: "Omarchy" },
        { id: "gemini", label: "Gemini" },
        { id: "ollama", label: "Ollama" },
        { id: "openai", label: "OpenAI" },
        { id: "anthropic", label: "Anthropic" },
        { id: "openrouter", label: "OpenRouter" }
    ]

    readonly property string iconGlyph: {
        if (daemonState === "confirming") return "󰀦";
        if (daemonState === "error") return "󰍭";
        if (daemonState === "speaking") return "󰕾";
        if (daemonState === "thinking" || daemonState === "executing") return "󰔟";
        if (daemonState === "recording" || daemonState === "speech" || daemonState === "listening" || daemonState === "armed" || daemonState === "live") return "󰍬";
        return "󰍭";
    }

    readonly property color stateColor: {
        if (daemonState === "confirming") return "#fab387";
        if (daemonState === "error") return "#f38ba8";
        if (daemonState === "speaking") return "#cba6f7";
        if (daemonState === "recording" || daemonState === "speech" || daemonState === "live") return "#a6e3a1";
        if (daemonState === "thinking" || daemonState === "executing") return "#f9e2af";
        return accentCol;
    }

    readonly property color overlayColor: {
        if (overlayKind === "preview") return "#f9e2af";
        if (overlayKind === "drag") return "#cba6f7";
        return accentCol;
    }

    readonly property color osdAccent: {
        if (osdKind === "confirm") return "#fab387";
        if (osdKind === "error") return "#f38ba8";
        if (osdKind === "success" || osdKind === "listening") return "#a6e3a1";
        return accentCol;
    }

    readonly property string tooltipBody: {
        var modeTag = daemonMode ? (" [" + daemonMode.toUpperCase() + "]") : "";
        var lines = ["Omadive Voice Control" + modeTag + " — " + daemonState];
        if (providerLabel) lines.push("Provider: " + providerLabel);
        if (speakReplies) lines.push("Spoken replies: ON");
        if (isConfirming && pendingTool) {
            lines.push("Pending confirmation: " + pendingTool);
            if (pendingReason) lines.push(pendingReason);
            lines.push("Left click: APPROVE | Right click: REJECT");
            return lines.join("\n");
        }
        if (detailText && detailText !== lastError && detailText !== ("Error: " + lastError)) {
            lines.push(detailText);
        }
        if (lastAction) lines.push("Last action: " + lastAction);
        if (lastReply) lines.push("Reply: " + lastReply);
        if (lastError) lines.push("Error: " + lastError);
        lines.push("Left click: On/Off | Right click: Quick Settings | Middle click: Stop");
        return lines.join("\n");
    }

    function runCliAction(args) {
        if (actionProcess.running) return;
        root.popupError = "";
        actionProcess.command = [root.cliCommand].concat(args);
        actionProcess.running = true;
    }

    function refreshHistory() {
        if (historyProcess.running) return;
        root.historyBuffer = "";
        historyProcess.command = [root.cliCommand, "history", "--json", "--limit", "5"];
        historyProcess.running = true;
    }

    function applyStatusJson(rawLine) {
        if (!rawLine || rawLine.trim().length === 0) return;
        try {
            var data = JSON.parse(rawLine);
            root.everConnected = true;
            root.cliMissing = false;
            if (data.ok === false && data.error) {
                root.popupError = String(data.error);
            } else if (data.ok === true) {
                root.popupError = "";
            }
            var payload = data.status ? data.status : data;
            var prevReply = root.lastReply;
            var prevAction = root.lastAction;
            if (payload.active !== undefined) root.active = Boolean(payload.active);
            if (payload.state !== undefined) root.daemonState = String(payload.state);
            if (payload.mode !== undefined) root.daemonMode = String(payload.mode);
            if (payload.speak_replies !== undefined) root.speakReplies = Boolean(payload.speak_replies);
            if (payload.provider !== undefined) {
                root.activeProvider = String(payload.provider);
                root.resolvedProvider = payload.resolved_provider ? String(payload.resolved_provider) : root.activeProvider;
                root.resolvedStt = payload.resolved_stt ? String(payload.resolved_stt) : (payload.stt_provider ? String(payload.stt_provider) : "");
                var shownProv = (root.activeProvider === "auto" && root.resolvedProvider && root.resolvedProvider !== "auto")
                    ? ("auto → " + root.resolvedProvider)
                    : root.activeProvider;
                var modelStr = payload.model ? String(payload.model) : "";
                var modelPart = (modelStr && modelStr !== "auto") ? ("/" + modelStr) : "";
                root.providerLabel = shownProv + modelPart;
            }
            if (payload.detail !== undefined) root.detailText = String(payload.detail);
            if (payload.last_reply !== undefined) root.lastReply = String(payload.last_reply);
            if (payload.last_action !== undefined) root.lastAction = String(payload.last_action);
            if (payload.last_error !== undefined) root.lastError = String(payload.last_error);
            if (payload.pending_confirmation && payload.pending_confirmation.tool) {
                root.pendingTool = String(payload.pending_confirmation.tool);
                root.pendingReason = payload.pending_confirmation.reason ? String(payload.pending_confirmation.reason) : "";
                root.pendingConfirmationId = payload.pending_confirmation.id ? String(payload.pending_confirmation.id) : "";
            } else {
                root.pendingTool = "";
                root.pendingReason = "";
                root.pendingConfirmationId = "";
            }
            if (payload.overlay_target && payload.overlay_target.x !== undefined && payload.overlay_target.y !== undefined) {
                root.overlayX = Number(payload.overlay_target.local_x !== undefined ? payload.overlay_target.local_x : payload.overlay_target.x);
                root.overlayY = Number(payload.overlay_target.local_y !== undefined ? payload.overlay_target.local_y : payload.overlay_target.y);
                root.overlayW = Number(payload.overlay_target.width || 0);
                root.overlayH = Number(payload.overlay_target.height || 0);
                root.overlayMonitor = payload.overlay_target.monitor ? String(payload.overlay_target.monitor) : "";
                root.overlayLabel = payload.overlay_target.label ? String(payload.overlay_target.label) : "";
                root.overlayKind = payload.overlay_target.kind ? String(payload.overlay_target.kind) : "click";
                root.overlayVisible = true;
            } else {
                root.overlayVisible = false;
                root.overlayMonitor = "";
            }
            if (payload.osd_toast && payload.osd_toast.message) {
                root.osdMessage = String(payload.osd_toast.message);
                root.osdSubtitle = payload.osd_toast.subtitle ? String(payload.osd_toast.subtitle) : "";
                root.osdGlyph = payload.osd_toast.icon ? String(payload.osd_toast.icon) : "󰍬";
                root.osdKind = payload.osd_toast.kind ? String(payload.osd_toast.kind) : "info";
                var durMs = Number(payload.osd_toast.duration_ms || 30000);
                root.osdDurationSec = Math.max(1, durMs / 1000.0);
                var exp = Number(
                    payload.osd_toast.expires_at !== undefined
                        ? payload.osd_toast.expires_at
                        : (payload.pending_confirmation && payload.pending_confirmation.expires_at !== undefined
                            ? payload.pending_confirmation.expires_at
                            : 0)
                );
                root.osdExpiresAt = exp;
                if (exp > 0) {
                    root.osdRemainingSec = Math.max(0, exp - (Date.now() / 1000.0));
                } else {
                    root.osdRemainingSec = root.osdDurationSec;
                }
                root.osdVisible = true;
            } else if (payload.osd_toast === null) {
                root.osdVisible = false;
                root.osdExpiresAt = 0;
            }
            if (root.popupOpen && (root.lastReply !== prevReply || root.lastAction !== prevAction)) {
                root.refreshHistory();
            }
        } catch (err) {
            // Ignore malformed status lines
        }
    }

    onPopupOpenChanged: {
        if (root.popupOpen) {
            root.refreshHistory();
        }
    }

    Process {
        id: watchProcess
        running: true
        command: [root.cliCommand, "status", "--watch"]
        stdout: SplitParser {
            onRead: function(line) {
                root.applyStatusJson(line);
            }
        }
        onExited: function(exitCode) {
            if (!root.everConnected && exitCode !== 0) {
                root.cliMissing = true;
                root.detailText = "Omadive CLI not found (run setup)";
            }
            restartTimer.restart();
        }
    }

    Timer {
        id: restartTimer
        interval: 3000
        repeat: false
        onTriggered: {
            watchProcess.running = true;
        }
    }

    Process {
        id: toggleProcess
        running: false
        command: [root.cliCommand, "toggle", "--autostart"]
        stdout: SplitParser {
            onRead: function(line) {
                root.applyStatusJson(line);
            }
        }
    }

    Process {
        id: cancelProcess
        running: false
        command: [root.cliCommand, "cancel"]
        stdout: SplitParser {
            onRead: function(line) {
                root.applyStatusJson(line);
            }
        }
    }

    Process {
        id: abortProcess
        running: false
        command: [root.cliCommand, "abort"]
        stdout: SplitParser {
            onRead: function(line) {
                root.applyStatusJson(line);
            }
        }
    }

    Process {
        id: confirmProcess
        running: false
        command: root.pendingConfirmationId ? [root.cliCommand, "confirm", root.pendingConfirmationId] : [root.cliCommand, "confirm"]
        stdout: SplitParser {
            onRead: function(line) {
                root.applyStatusJson(line);
            }
        }
    }

    Process {
        id: rejectProcess
        running: false
        command: root.pendingConfirmationId ? [root.cliCommand, "reject", root.pendingConfirmationId] : [root.cliCommand, "reject"]
        stdout: SplitParser {
            onRead: function(line) {
                root.applyStatusJson(line);
            }
        }
    }

    Process {
        id: actionProcess
        running: false
        stdout: SplitParser {
            onRead: function(line) {
                root.applyStatusJson(line);
            }
        }
        stderr: SplitParser {
            onRead: function(line) {
                if (line && line.trim().length > 0) {
                    root.popupError = line.trim();
                }
            }
        }
    }

    Process {
        id: historyProcess
        running: false
        stdout: SplitParser {
            onRead: function(line) {
                root.historyBuffer += line + "\n";
            }
        }
        onExited: function() {
            try {
                var parsed = JSON.parse(root.historyBuffer.trim());
                if (Array.isArray(parsed)) {
                    root.recentHistory = parsed.reverse();
                }
            } catch (err) {
                // Keep previous history on parse error
            }
        }
    }

    // Click-outside dismiss backdrop for the Quick-Settings Popup
    PanelWindow {
        id: popupBackdrop
        screen: root.hostScreen
        visible: root.popupOpen
        color: "transparent"
        exclusionMode: ExclusionMode.Ignore
        WlrLayershell.layer: WlrLayer.Top
        WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
        anchors {
            top: true
            bottom: true
            left: true
            right: true
        }

        MouseArea {
            anchors.fill: parent
            acceptedButtons: Qt.LeftButton | Qt.RightButton
            onClicked: root.popupOpen = false
        }
    }

    // Quick-Settings Popup Card (right-click on bar icon)
    PopupWindow {
        id: quickPopup
        visible: root.popupOpen
        color: "transparent"
        implicitWidth: 356
        implicitHeight: popupCard.implicitHeight + 8

        anchor {
            item: buttonItem
            edges: Edges.Bottom | Edges.Right
            gravity: Edges.Bottom | Edges.Left
            adjustment: PopupAdjustment.Slide | PopupAdjustment.Flip
        }

        Rectangle {
            id: popupCard
            anchors.top: parent.top
            anchors.topMargin: 6
            anchors.left: parent.left
            anchors.right: parent.right
            implicitHeight: cardColumn.implicitHeight + 24
            radius: 12
            color: root.surfaceBg
            border.color: root.isConfirming ? "#fab387" : root.borderCol
            border.width: 1

            ColumnLayout {
                id: cardColumn
                anchors.fill: parent
                anchors.margins: 12
                spacing: 10

                // Header: status + Toggle / Abort / Close
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8

                    Text {
                        text: root.iconGlyph
                        color: root.stateColor
                        font.pixelSize: 16
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 1

                        Text {
                            text: "Omadive"
                            color: root.textPrimary
                            font.pixelSize: 13
                            font.bold: true
                        }

                        Text {
                            text: root.providerLabel ? (root.daemonState + " · " + root.providerLabel) : root.daemonState
                            color: root.textMuted
                            font.pixelSize: 11
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }

                    Rectangle {
                        implicitWidth: toggleBtnText.implicitWidth + 14
                        implicitHeight: 24
                        radius: 6
                        color: root.active ? "#a6e3a1" : root.surfaceAlt

                        Text {
                            id: toggleBtnText
                            anchors.centerIn: parent
                            text: root.active ? "On" : "Off"
                            color: root.active ? "#11111b" : root.textPrimary
                            font.pixelSize: 11
                            font.bold: true
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (!toggleProcess.running) toggleProcess.running = true;
                            }
                        }
                    }

                    Rectangle {
                        visible: root.active || root.daemonState === "thinking" || root.daemonState === "executing" || root.isConfirming
                        implicitWidth: abortBtnText.implicitWidth + 12
                        implicitHeight: 24
                        radius: 6
                        color: "#f38ba8"

                        Text {
                            id: abortBtnText
                            anchors.centerIn: parent
                            text: "Abort"
                            color: "#11111b"
                            font.pixelSize: 11
                            font.bold: true
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (!abortProcess.running) abortProcess.running = true;
                            }
                        }
                    }

                    Rectangle {
                        implicitWidth: 24
                        implicitHeight: 24
                        radius: 6
                        color: root.surfaceAlt

                        Text {
                            anchors.centerIn: parent
                            text: "×"
                            color: root.textMuted
                            font.pixelSize: 14
                            font.bold: true
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.popupOpen = false
                        }
                    }
                }

                // First-Run Setup Banner (shown if marketplace plugin was installed before the omadive CLI)
                Rectangle {
                    visible: root.cliMissing
                    Layout.fillWidth: true
                    implicitHeight: setupHintText.implicitHeight + 12
                    radius: 6
                    color: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.14)
                    border.color: root.accentCol
                    border.width: 1

                    Text {
                        id: setupHintText
                        anchors.fill: parent
                        anchors.margins: 6
                        text: "Omadive CLI not found on PATH.\nInstall from github.com/webmatze/omadive, then run:\nomadive setup --setup-omarchy --install-bindings --install-service"
                        color: root.textPrimary
                        font.pixelSize: 11
                        wrapMode: Text.WordWrap
                    }
                }

                // Inline Error Banner (shows failed provider hot-swap or daemon error)
                Rectangle {
                    readonly property string activeErr: root.popupError.length > 0 ? root.popupError : root.lastError
                    readonly property bool needsSetupTip: activeErr.indexOf("No AI provider") !== -1
                        || activeErr.indexOf("API key") !== -1
                        || activeErr.indexOf("No voice model") !== -1
                        || activeErr.indexOf("No model found") !== -1
                    visible: activeErr.length > 0
                    Layout.fillWidth: true
                    implicitHeight: errCol.implicitHeight + 12
                    radius: 6
                    color: Qt.rgba(0.95, 0.55, 0.66, 0.16)
                    border.color: "#f38ba8"
                    border.width: 1

                    ColumnLayout {
                        id: errCol
                        anchors.fill: parent
                        anchors.margins: 6
                        spacing: 4

                        Text {
                            text: parent.parent.activeErr
                            color: "#f38ba8"
                            font.pixelSize: 11
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                        }

                        Text {
                            visible: parent.parent.needsSetupTip
                            text: "Tip: run `omadive setup --setup-omarchy` for zero-config local Omarchy models."
                            color: root.textMuted
                            font.pixelSize: 10
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                        }
                    }
                }

                // Pending Confirmation Banner (visible when destructive/guarded tool awaits approval)
                Rectangle {
                    visible: root.isConfirming && root.pendingTool.length > 0
                    Layout.fillWidth: true
                    implicitHeight: confirmCol.implicitHeight + 16
                    radius: 8
                    color: Qt.rgba(0.98, 0.70, 0.53, 0.16)
                    border.color: "#fab387"
                    border.width: 1

                    ColumnLayout {
                        id: confirmCol
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 6

                        Text {
                            text: "Confirm action: " + root.pendingTool
                            color: "#fab387"
                            font.pixelSize: 12
                            font.bold: true
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }

                        Text {
                            visible: root.pendingReason.length > 0
                            text: root.pendingReason
                            color: root.textPrimary
                            font.pixelSize: 11
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8

                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: 28
                                radius: 6
                                color: "#a6e3a1"

                                Text {
                                    anchors.centerIn: parent
                                    text: "Approve"
                                    color: "#11111b"
                                    font.pixelSize: 12
                                    font.bold: true
                                }

                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (!confirmProcess.running) confirmProcess.running = true;
                                    }
                                }
                            }

                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: 28
                                radius: 6
                                color: "#f38ba8"

                                Text {
                                    anchors.centerIn: parent
                                    text: "Reject"
                                    color: "#11111b"
                                    font.pixelSize: 12
                                    font.bold: true
                                }

                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (!rejectProcess.running) rejectProcess.running = true;
                                    }
                                }
                            }
                        }
                    }
                }

                // Activation Mode (PTT / VAD / Live) + Spoken Replies (TTS)
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 5

                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 28
                        radius: 6
                        color: root.daemonMode === "ptt" ? root.accentCol : root.surfaceAlt

                        Text {
                            anchors.centerIn: parent
                            text: "PTT"
                            color: root.daemonMode === "ptt" ? "#11111b" : root.textPrimary
                            font.pixelSize: 11
                            font.bold: root.daemonMode === "ptt"
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.runCliAction(["mode", "ptt"])
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 28
                        radius: 6
                        color: root.daemonMode === "vad" ? root.accentCol : root.surfaceAlt

                        Text {
                            anchors.centerIn: parent
                            text: "VAD"
                            color: root.daemonMode === "vad" ? "#11111b" : root.textPrimary
                            font.pixelSize: 11
                            font.bold: root.daemonMode === "vad"
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.runCliAction(["mode", "vad"])
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 28
                        radius: 6
                        color: root.daemonMode === "live" ? "#a6e3a1" : root.surfaceAlt

                        Text {
                            anchors.centerIn: parent
                            text: "Live"
                            color: root.daemonMode === "live" ? "#11111b" : root.textPrimary
                            font.pixelSize: 11
                            font.bold: root.daemonMode === "live"
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.runCliAction(["mode", "live"])
                        }
                    }

                    Rectangle {
                        implicitWidth: ttsLabel.implicitWidth + 14
                        implicitHeight: 28
                        radius: 6
                        color: root.speakReplies ? "#cba6f7" : root.surfaceAlt

                        Text {
                            id: ttsLabel
                            anchors.centerIn: parent
                            text: root.speakReplies ? "TTS On" : "TTS Off"
                            color: root.speakReplies ? "#11111b" : root.textMuted
                            font.pixelSize: 11
                            font.bold: root.speakReplies
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.runCliAction(["tts", root.speakReplies ? "off" : "on"])
                        }
                    }
                }

                // AI Provider Hot-Swap Grid
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 5

                    Text {
                        text: "AI Provider"
                        color: root.textMuted
                        font.pixelSize: 11
                        font.bold: true
                    }

                    Rectangle {
                        readonly property bool isAutoSelected: root.activeProvider === "auto" || root.activeProvider === ""
                        Layout.fillWidth: true
                        implicitHeight: 26
                        radius: 6
                        color: isAutoSelected ? root.accentCol : root.surfaceAlt

                        Text {
                            anchors.centerIn: parent
                            text: (root.activeProvider === "auto" && root.resolvedProvider && root.resolvedProvider !== "auto")
                                ? ("Auto (" + root.resolvedProvider + ")")
                                : "Auto (Omarchy / Env)"
                            color: parent.isAutoSelected ? "#11111b" : root.textPrimary
                            font.pixelSize: 11
                            font.bold: parent.isAutoSelected
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.runCliAction(["provider", "auto"])
                        }
                    }

                    GridLayout {
                        Layout.fillWidth: true
                        columns: 3
                        columnSpacing: 6
                        rowSpacing: 6

                        Repeater {
                            model: root.providerOptions
                            delegate: Rectangle {
                                required property var modelData
                                readonly property bool isSelected: root.activeProvider === modelData.id
                                Layout.fillWidth: true
                                implicitHeight: 26
                                radius: 6
                                color: isSelected ? root.accentCol : root.surfaceAlt

                                Text {
                                    anchors.centerIn: parent
                                    text: modelData.label
                                    color: isSelected ? "#11111b" : root.textPrimary
                                    font.pixelSize: 11
                                    font.bold: isSelected
                                }

                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: root.runCliAction(["provider", modelData.id])
                                }
                            }
                        }
                    }
                }

                // Divider
                Rectangle {
                    Layout.fillWidth: true
                    height: 1
                    color: root.borderCol
                }

                // Recent History (last 5 commands from `omadive history --json --limit 5`)
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 4

                    RowLayout {
                        Layout.fillWidth: true

                        Text {
                            text: "Recent Commands"
                            color: root.textMuted
                            font.pixelSize: 11
                            font.bold: true
                            Layout.fillWidth: true
                        }

                        Text {
                            text: "Refresh"
                            color: root.accentCol
                            font.pixelSize: 10

                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: root.refreshHistory()
                            }
                        }
                    }

                    Text {
                        visible: root.recentHistory.length === 0
                        text: "No commands recorded yet."
                        color: root.textMuted
                        font.pixelSize: 11
                    }

                    Repeater {
                        model: root.recentHistory
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            implicitHeight: histCol.implicitHeight + 10
                            radius: 6
                            color: root.surfaceAlt

                            ColumnLayout {
                                id: histCol
                                anchors.fill: parent
                                anchors.margins: 5
                                spacing: 2

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6

                                    Rectangle {
                                        width: 7
                                        height: 7
                                        radius: 3.5
                                        color: modelData.ok ? "#a6e3a1" : "#f38ba8"
                                    }

                                    Text {
                                        text: modelData.command ? String(modelData.command) : "(voice)"
                                        color: root.textPrimary
                                        font.pixelSize: 11
                                        font.bold: true
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }

                                    Text {
                                        text: modelData.provider ? String(modelData.provider) : ""
                                        color: root.textMuted
                                        font.pixelSize: 10
                                    }
                                }

                                Text {
                                    visible: Boolean(modelData.reply || modelData.error)
                                    text: modelData.reply ? String(modelData.reply) : String(modelData.error || "")
                                    color: modelData.ok ? root.textMuted : "#f38ba8"
                                    font.pixelSize: 10
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Click-through Layer-Shell overlay showing live pointer targets & preview highlights
    PanelWindow {
        id: targetOverlay
        screen: root.hostScreen
        visible: root.overlayVisible && root.overlayMatchesScreen
        color: "transparent"
        exclusionMode: ExclusionMode.Ignore
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
        anchors {
            top: true
            bottom: true
            left: true
            right: true
        }
        mask: Region {}

        // Bounding-box highlight (for drag or box overlays)
        Rectangle {
            visible: root.overlayW > 0 && root.overlayH > 0
            x: root.overlayX
            y: root.overlayY
            width: root.overlayW
            height: root.overlayH
            radius: 6
            color: Qt.rgba(root.overlayColor.r, root.overlayColor.g, root.overlayColor.b, 0.14)
            border.color: root.overlayColor
            border.width: 2
        }

        // Point reticle (for click / move / preview overlays)
        Rectangle {
            visible: !(root.overlayW > 0 && root.overlayH > 0)
            x: root.overlayX - 18
            y: root.overlayY - 18
            width: 36
            height: 36
            radius: 18
            color: Qt.rgba(root.overlayColor.r, root.overlayColor.g, root.overlayColor.b, 0.22)
            border.color: root.overlayColor
            border.width: 2.5

            Rectangle {
                anchors.centerIn: parent
                width: 6
                height: 6
                radius: 3
                color: root.overlayColor
            }
        }

        // Floating pill label
        Rectangle {
            visible: root.overlayLabel.length > 0
            x: Math.max(12, Math.min(targetOverlay.width - width - 12, root.overlayX + 22))
            y: Math.max(12, root.overlayY - 14)
            width: labelText.implicitWidth + 16
            height: labelText.implicitHeight + 8
            radius: 6
            color: "#dd1e1e2e"
            border.color: root.overlayColor
            border.width: 1

            Text {
                id: labelText
                anchors.centerIn: parent
                text: root.overlayLabel
                color: "#cdd6f4"
                font.pixelSize: 12
                font.bold: true
            }
        }
    }

    // Native Omadive multi-line OSD toast (click-through for info; interactive Approve/Cancel + countdown ring for confirmations)
    Timer {
        id: osdCountdownTimer
        interval: 80
        repeat: true
        running: root.osdIsConfirm && root.osdExpiresAt > 0
        onTriggered: {
            root.osdRemainingSec = Math.max(0, root.osdExpiresAt - (Date.now() / 1000.0));
            countdownRing.requestPaint();
        }
    }

    Region {
        id: osdEmptyMask
    }

    Region {
        id: osdConfirmCardMask
        item: osdCard
    }

    PanelWindow {
        id: osdToastWindow
        screen: root.hostScreen
        visible: root.osdVisible || osdCard.opacity > 0.01
        color: "transparent"
        exclusionMode: ExclusionMode.Ignore
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
        anchors {
            top: true
            bottom: true
            left: true
            right: true
        }
        mask: root.osdIsConfirm ? osdConfirmCardMask : osdEmptyMask

        readonly property int remainingSecsInt: Math.max(0, Math.ceil(root.osdRemainingSec))
        readonly property string effectiveSubtitle: {
            if (root.osdIsConfirm) {
                var cd = "Cancels in " + remainingSecsInt + " s";
                return root.osdSubtitle.length > 0 ? (root.osdSubtitle + "  ·  " + cd) : cd;
            }
            return root.osdSubtitle;
        }

        TextMetrics {
            id: osdMsgMetrics
            font: osdMsgText.font
            text: root.osdMessage
        }

        TextMetrics {
            id: osdSubMetrics
            font: osdSubText.font
            text: osdToastWindow.effectiveSubtitle
        }

        readonly property real actionControlsWidth: root.osdIsConfirm ? (1 + 12 + cancelBtn.implicitWidth + 8 + approveBtn.implicitWidth + 12) : 0
        readonly property real badgeWidth: root.osdIsConfirm ? 34 : 28
        readonly property real maxTextWidth: Math.min(
            root.osdIsConfirm ? 380 : 540,
            Math.max(220, (root.hostScreen ? root.hostScreen.width * 0.56 : 560) - (badgeWidth + 44 + actionControlsWidth))
        )
        readonly property real resolvedTextWidth: Math.min(
            maxTextWidth,
            Math.max(120, Math.ceil(Math.max(osdMsgMetrics.advanceWidth, osdSubMetrics.advanceWidth)) + 6)
        )

        Rectangle {
            id: osdCard
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 42
            width: resolvedCardWidth
            height: osdContentRow.implicitHeight + 20
            radius: (root.osdIsConfirm && height <= 64) ? (height / 2) : 14
            color: root.surfaceBg
            border.color: (root.osdKind === "confirm" || root.osdKind === "error") ? root.osdAccent : root.borderCol
            border.width: root.osdIsConfirm ? 1.5 : 1
            opacity: root.osdVisible ? 1.0 : 0.0

            readonly property real resolvedCardWidth: osdToastWindow.resolvedTextWidth + osdToastWindow.badgeWidth + 12 + osdToastWindow.actionControlsWidth + 32

            Behavior on opacity {
                NumberAnimation { duration: 150; easing.type: Easing.OutCubic }
            }

            RowLayout {
                id: osdContentRow
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 16
                anchors.topMargin: 10
                anchors.bottomMargin: 10
                spacing: 12

                // Circular countdown ring (for confirmations)
                Item {
                    visible: root.osdIsConfirm
                    Layout.preferredWidth: 34
                    Layout.preferredHeight: 34
                    Layout.alignment: Qt.AlignVCenter

                    Canvas {
                        id: countdownRing
                        anchors.fill: parent
                        onPaint: {
                            var ctx = getContext("2d");
                            ctx.clearRect(0, 0, width, height);
                            var cx = width / 2;
                            var cy = height / 2;
                            var r = (Math.min(width, height) / 2) - 2.5;
                            var frac = root.osdDurationSec > 0 ? Math.max(0, Math.min(1, root.osdRemainingSec / root.osdDurationSec)) : 0;

                            // Background track ring
                            ctx.beginPath();
                            ctx.arc(cx, cy, r, 0, Math.PI * 2, false);
                            ctx.lineWidth = 2.6;
                            ctx.strokeStyle = Qt.rgba(root.osdAccent.r, root.osdAccent.g, root.osdAccent.b, 0.22);
                            ctx.stroke();

                            // Active remaining arc (clockwise from 12 o'clock)
                            if (frac > 0.005) {
                                ctx.beginPath();
                                ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + (Math.PI * 2 * frac), false);
                                ctx.lineWidth = 2.6;
                                ctx.lineCap = "round";
                                ctx.strokeStyle = root.osdAccent;
                                ctx.stroke();
                            }
                        }

                        Connections {
                            target: root
                            function onOsdVisibleChanged() { countdownRing.requestPaint(); }
                            function onOsdRemainingSecChanged() { countdownRing.requestPaint(); }
                        }
                    }

                    Text {
                        anchors.centerIn: parent
                        text: String(osdToastWindow.remainingSecsInt)
                        color: root.textPrimary
                        font.pixelSize: 12
                        font.bold: true
                    }
                }

                // Compact tinted icon pill (for normal info/success/error toasts)
                Rectangle {
                    visible: !root.osdIsConfirm
                    Layout.preferredWidth: 28
                    Layout.preferredHeight: 28
                    Layout.alignment: Qt.AlignTop
                    radius: 7
                    color: Qt.rgba(root.osdAccent.r, root.osdAccent.g, root.osdAccent.b, 0.16)

                    Text {
                        anchors.centerIn: parent
                        text: root.osdGlyph
                        color: root.osdAccent
                        font.pixelSize: 15
                    }
                }

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.alignment: Qt.AlignVCenter
                    spacing: 2

                    Text {
                        id: osdMsgText
                        Layout.preferredWidth: osdToastWindow.resolvedTextWidth
                        Layout.maximumWidth: osdToastWindow.maxTextWidth
                        text: root.osdMessage
                        color: root.textPrimary
                        font.pixelSize: root.osdIsConfirm ? 14 : 13
                        font.weight: root.osdIsConfirm ? Font.DemiBold : Font.Medium
                        wrapMode: Text.WordWrap
                        maximumLineCount: 4
                        elide: Text.ElideRight
                        lineHeight: 1.25
                    }

                    Text {
                        id: osdSubText
                        visible: osdToastWindow.effectiveSubtitle.length > 0
                        Layout.preferredWidth: osdToastWindow.resolvedTextWidth
                        Layout.maximumWidth: osdToastWindow.maxTextWidth
                        text: osdToastWindow.effectiveSubtitle
                        color: root.textMuted
                        font.pixelSize: 11
                        wrapMode: Text.WordWrap
                        maximumLineCount: 2
                        elide: Text.ElideRight
                        lineHeight: 1.2
                    }
                }

                // Vertical divider before action buttons
                Rectangle {
                    visible: root.osdIsConfirm
                    Layout.preferredWidth: 1
                    Layout.preferredHeight: 24
                    Layout.alignment: Qt.AlignVCenter
                    color: root.borderCol
                }

                // Cancel button (rejects confirmation)
                Rectangle {
                    id: cancelBtn
                    visible: root.osdIsConfirm
                    Layout.alignment: Qt.AlignVCenter
                    implicitWidth: cancelBtnLabel.implicitWidth + 24
                    implicitHeight: 30
                    radius: 15
                    color: cancelMouse.containsMouse ? Qt.rgba(root.textPrimary.r, root.textPrimary.g, root.textPrimary.b, 0.18) : root.surfaceAlt

                    Text {
                        id: cancelBtnLabel
                        anchors.centerIn: parent
                        text: "Cancel"
                        color: root.textPrimary
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                    }

                    MouseArea {
                        id: cancelMouse
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            if (!rejectProcess.running) rejectProcess.running = true;
                        }
                    }
                }

                // Approve button (approves confirmation immediately)
                Rectangle {
                    id: approveBtn
                    visible: root.osdIsConfirm
                    Layout.alignment: Qt.AlignVCenter
                    implicitWidth: approveBtnLabel.implicitWidth + 24
                    implicitHeight: 30
                    radius: 15
                    color: approveMouse.containsMouse ? Qt.rgba(root.osdAccent.r, root.osdAccent.g, root.osdAccent.b, 0.30) : Qt.rgba(root.osdAccent.r, root.osdAccent.g, root.osdAccent.b, 0.16)
                    border.color: Qt.rgba(root.osdAccent.r, root.osdAccent.g, root.osdAccent.b, 0.65)
                    border.width: 1

                    Text {
                        id: approveBtnLabel
                        anchors.centerIn: parent
                        text: "Approve"
                        color: root.osdAccent
                        font.pixelSize: 12
                        font.bold: true
                    }

                    MouseArea {
                        id: approveMouse
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            if (!confirmProcess.running) confirmProcess.running = true;
                        }
                    }
                }
            }
        }
    }

    Component {
        id: activeGlyphComponent
        Text {
            anchors.centerIn: parent
            text: root.iconGlyph
            color: root.stateColor
            font.pixelSize: 15
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }

    Ui.BarIconButton {
        id: buttonItem
        anchors.fill: parent
        bar: root.bar
        opticalSize: Math.max(12, root.resolvedBarSize - (Commons.Style && Commons.Style.space ? Commons.Style.space(6) : 6))
        text: root.iconGlyph
        iconComponent: (root.active || root.isConfirming || root.daemonState === "recording" || root.daemonState === "error") ? activeGlyphComponent : null
        tooltipText: root.tooltipBody

        onPressed: function(buttonCode) {
            if (root.isConfirming) {
                if (buttonCode === Qt.RightButton) {
                    if (!rejectProcess.running) rejectProcess.running = true;
                } else {
                    if (!confirmProcess.running) confirmProcess.running = true;
                }
                return;
            }
            if (buttonCode === Qt.RightButton) {
                root.popupOpen = !root.popupOpen;
            } else if (buttonCode === Qt.MiddleButton) {
                if (!cancelProcess.running) cancelProcess.running = true;
            } else {
                if (!toggleProcess.running) toggleProcess.running = true;
            }
        }
    }
}
