import QtQuick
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
    property string providerLabel: ""
    property string detailText: "Omadive (click to start)"
    property string lastReply: ""
    property string lastAction: ""
    property string lastError: ""
    property string pendingTool: ""
    property string pendingReason: ""
    property string pendingConfirmationId: ""

    // Click-through visual target overlay state (Phase 2B)
    property bool overlayVisible: false
    property real overlayX: 0
    property real overlayY: 0
    property real overlayW: 0
    property real overlayH: 0
    property string overlayMonitor: ""
    property string overlayLabel: ""
    property string overlayKind: "click"

    readonly property bool overlayMatchesScreen: !overlayMonitor || !root.screen || !root.screen.name || root.screen.name === overlayMonitor

    readonly property bool isConfirming: daemonState === "confirming"

    readonly property string iconGlyph: {
        if (daemonState === "confirming") return "󰀦";
        if (daemonState === "error") return "󰍭";
        if (daemonState === "thinking" || daemonState === "executing") return "󰔟";
        if (daemonState === "recording" || daemonState === "speech" || daemonState === "listening" || daemonState === "armed") return "󰍬";
        return "󰍭";
    }

    readonly property color stateColor: {
        if (daemonState === "confirming") return "#fab387";
        if (daemonState === "error") return "#f38ba8";
        if (daemonState === "recording" || daemonState === "speech") return "#a6e3a1";
        if (daemonState === "thinking" || daemonState === "executing") return "#f9e2af";
        return "#89b4fa";
    }

    readonly property color overlayColor: {
        if (overlayKind === "preview") return "#f9e2af";
        if (overlayKind === "drag") return "#cba6f7";
        return "#89b4fa";
    }

    readonly property string tooltipBody: {
        var modeTag = daemonMode ? (" [" + daemonMode.toUpperCase() + "]") : "";
        var lines = ["Omadive Voice Control" + modeTag + " — " + daemonState];
        if (providerLabel) lines.push("Provider: " + providerLabel);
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
        lines.push("Left click: On/Off | Right click: Stop");
        return lines.join("\n");
    }

    function applyStatusJson(rawLine) {
        if (!rawLine || rawLine.trim().length === 0) return;
        try {
            var data = JSON.parse(rawLine);
            var payload = data.status ? data.status : data;
            if (payload.active !== undefined) root.active = Boolean(payload.active);
            if (payload.state !== undefined) root.daemonState = String(payload.state);
            if (payload.mode !== undefined) root.daemonMode = String(payload.mode);
            if (payload.provider !== undefined) {
                var modelPart = payload.model ? ("/" + String(payload.model)) : "";
                root.providerLabel = String(payload.provider) + modelPart;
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
        } catch (err) {
            // Ignore malformed status lines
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
        onExited: function() {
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

    // Click-through Layer-Shell overlay showing live pointer targets & preview highlights
    PanelWindow {
        id: targetOverlay
        screen: root.screen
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
                if (!cancelProcess.running) cancelProcess.running = true;
            } else {
                if (!toggleProcess.running) toggleProcess.running = true;
            }
        }
    }
}
