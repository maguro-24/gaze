// Eye Monitor Switcher - GNOME Shell extension.
//
// Exposes two D-Bus methods on the session bus (via org.gnome.Shell):
//   org.eyeswitch.Focus.ListMonitors() -> JSON [{gnomeIndex,x,y,w,h}, ...]
//   org.eyeswitch.Focus.FocusMonitor(i) -> "ok" | "no window" | "error: ..."
// Monitors are numbered left-to-right (then top-to-bottom), 0-based, to match
// the numbering used by the Python app.

import Gio from 'gi://Gio';
import Meta from 'gi://Meta';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';

const IFACE = `
<node>
  <interface name="org.eyeswitch.Focus">
    <method name="ListMonitors">
      <arg type="s" direction="out" name="json"/>
    </method>
    <method name="FocusMonitor">
      <arg type="i" direction="in" name="index"/>
      <arg type="s" direction="out" name="result"/>
    </method>
  </interface>
</node>`;

export default class EyeSwitchExtension extends Extension {
    enable() {
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE, this);
        this._dbus.export(Gio.DBus.session, '/org/eyeswitch/Focus');
    }

    disable() {
        if (this._dbus) {
            this._dbus.unexport();
            this._dbus = null;
        }
    }

    _sortedMonitors() {
        const mons = Main.layoutManager.monitors.map(m => ({
            gnomeIndex: m.index,
            x: m.x,
            y: m.y,
            w: m.width,
            h: m.height,
        }));
        mons.sort((a, b) => a.x - b.x || a.y - b.y);
        return mons;
    }

    ListMonitors() {
        return JSON.stringify(this._sortedMonitors());
    }

    FocusMonitor(index) {
        try {
            const mons = this._sortedMonitors();
            if (index < 0 || index >= mons.length)
                return 'error: no such monitor';
            const target = mons[index].gnomeIndex;

            // Windows on the current workspace, most recently used first.
            const workspace = global.workspace_manager.get_active_workspace();
            const windows = global.display.get_tab_list(Meta.TabList.NORMAL, workspace);
            const win = windows.find(w => w.get_monitor() === target && !w.minimized);
            if (!win)
                return 'no window';

            if (global.display.focus_window !== win)
                Main.activateWindow(win);
            return 'ok';
        } catch (e) {
            return `error: ${e.message}`;
        }
    }
}
