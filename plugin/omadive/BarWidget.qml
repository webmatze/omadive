import QtQuick
import Quickshell
import Quickshell.Io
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
    property string detailText: "Omadive (Klick zum Starten)"
    property string lastReply: ""
    property string lastAction: ""
    property string lastError: ""

    readonly property string iconGlyph: {
        if (daemonState === "error") return "󰍭";
        if (daemonState === "thinking" || daemonState === "executing") return "󰔟";
        if (daemonState === "recording" || daemonState === "speech" || daemonState === "listening" || daemonState === "armed") return "󰍬";
        return "󰍭";
    }

    readonly property color stateColor: {
        if (daemonState === "error") return "#f38ba8";
        if (daemonState === "recording" || daemonState === "speech") return "#a6e3a1";
        if (daemonState === "thinking" || daemonState === "executing") return "#f9e2af";
        return "#89b4fa";
    }

    readonly property string tooltipBody: {
        var modeTag = daemonMode ? (" [" + daemonMode.toUpperCase() + "]") : "";
        var lines = ["Omadive Voice Control" + modeTag + " — " + daemonState];
        if (detailText) lines.push(detailText);
        if (lastAction) lines.push("Letzte Aktion: " + lastAction);
        if (lastReply) lines.push("Antwort: " + lastReply);
        if (lastError) lines.push("Fehler: " + lastError);
        lines.push("Linksklick: An/Aus | Rechtsklick: Stopp");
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
            if (payload.detail !== undefined) root.detailText = String(payload.detail);
            if (payload.last_reply !== undefined) root.lastReply = String(payload.last_reply);
            if (payload.last_action !== undefined) root.lastAction = String(payload.last_action);
            if (payload.last_error !== undefined) root.lastError = String(payload.last_error);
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
        iconComponent: (root.active || root.daemonState === "recording" || root.daemonState === "error") ? activeGlyphComponent : null
        tooltipText: root.tooltipBody

        onPressed: function(buttonCode) {
            if (buttonCode === Qt.RightButton) {
                if (!cancelProcess.running) cancelProcess.running = true;
            } else {
                if (!toggleProcess.running) toggleProcess.running = true;
            }
        }
    }
}
