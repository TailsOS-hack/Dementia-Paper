import AppKit
import WebKit
import Foundation

// Native shell for the local research viewer. A single trusted loopback origin
// is bound to an ephemeral port. No arbitrary remote navigation is allowed.
@MainActor
final class Workspace: NSObject, NSApplicationDelegate, NSWindowDelegate, WKUIDelegate, WKNavigationDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var server: Process?
    var port: Int?
    var stopping = false
    var splash: NSTextField!

    func applicationDidFinishLaunching(_ notice: Notification) {
        NSApp.setActivationPolicy(.regular)
        let menu=NSMenu()
        let root=NSMenuItem()
        menu.addItem(root)
        let appMenu=NSMenu()
        appMenu.addItem(withTitle:"About Cortex", action:#selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent:"")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle:"Hide Cortex", action:#selector(NSApplication.hide(_:)), keyEquivalent:"h")
        appMenu.addItem(withTitle:"Quit Cortex", action:#selector(NSApplication.terminate(_:)), keyEquivalent:"q")
        root.submenu=appMenu
        let edit=NSMenuItem(title:"Edit",action:nil,keyEquivalent:"")
        menu.addItem(edit)
        let actions=NSMenu(title:"Edit")
        for (title,sel,key) in [("Cut","cut:","x"),("Copy","copy:","c"),("Paste","paste:","v"),("Select All","selectAll:","a")] {
            actions.addItem(withTitle:title,action:Selector(sel),keyEquivalent:key)
        }
        edit.submenu=actions
        let view=NSMenuItem(title:"Window",action:nil,keyEquivalent:"")
        let commands=NSMenu(title:"Window")
        commands.addItem(withTitle:"Minimize",action:#selector(NSWindow.performMiniaturize(_:)),keyEquivalent:"m")
        commands.addItem(withTitle:"Close",action:#selector(NSWindow.performClose(_:)),keyEquivalent:"w")
        view.submenu=commands
        menu.addItem(view)
        NSApp.mainMenu=menu
        let size=NSScreen.main?.visibleFrame.size ?? NSSize(width:1440,height:940)
        let frame=NSRect(x:0,y:0,width:min(size.width-32,1560),height:min(size.height-60,1010))
        window=NSWindow(contentRect:frame,styleMask:[.titled,.closable,.resizable,.miniaturizable],backing:.buffered,defer:false)
        window.appearance=NSAppearance(named:.darkAqua)
        window.title="Cortex"
        window.minSize=NSSize(width:840,height:635)
        window.isReleasedWhenClosed=false
        window.isRestorable=false
        window.delegate=self
        window.center()
        let config=WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.preferences.javaScriptCanOpenWindowsAutomatically=false
        web=WKWebView(frame:frame,configuration:config)
        web.autoresizingMask=[.width,.height]
        web.uiDelegate=self
        web.navigationDelegate=self
        web.underPageBackgroundColor=NSColor(red:0.03,green:0.05,blue:0.07,alpha:1)
        window.contentView=web
        splash=NSTextField(labelWithString:"Starting Cortex on this Mac…")
        splash.textColor=NSColor.secondaryLabelColor
        splash.translatesAutoresizingMaskIntoConstraints=false
        web.addSubview(splash)
        NSLayoutConstraint.activate([splash.centerXAnchor.constraint(equalTo:web.centerXAnchor),
                                     splash.centerYAnchor.constraint(equalTo:web.centerYAnchor)])
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps:true)
        launch()
    }

    func launch() {
        guard let base=Bundle.main.resourceURL else { fail();return }
        let task=Process()
        task.executableURL=base.appendingPathComponent("runtime/bin/python3.12")
        task.currentDirectoryURL=base
        task.environment=["PATH":"/usr/bin:/bin","LC_ALL":"en_US.UTF-8","TMPDIR":NSTemporaryDirectory(),
                          "HOME":NSHomeDirectory(),"VECLIB_MAXIMUM_THREADS":"4","OMP_NUM_THREADS":"4"]
        task.arguments=["-I","-B",base.appendingPathComponent("cortex/server.py").path,
                        "--parent",String(ProcessInfo.processInfo.processIdentifier)]
        let pipe=Pipe()
        task.standardOutput=pipe
        task.standardError=FileHandle.nullDevice
        task.standardInput=FileHandle.nullDevice
        task.terminationHandler={ [weak self] _ in
            DispatchQueue.main.async {
                if let me=self,!me.stopping {me.fail()}
            }
        }
        server=task
        do {try task.run()} catch {fail();return}
        DispatchQueue.global(qos:.userInitiated).async { [weak self] in
            let data=pipe.fileHandleForReading.availableData
            guard let text=String(data:data,encoding:.utf8)?.trimmingCharacters(in:.whitespacesAndNewlines),
                  let url=URL(string:text),url.scheme=="http",url.host=="127.0.0.1",
                  let port=url.port,port>0,url.path=="/" else {return}
            DispatchQueue.main.async { [weak self] in
                self?.port=port
                self?.web.load(URLRequest(url:url,cachePolicy:.reloadIgnoringLocalCacheData,timeoutInterval:30))
            }
        }
        DispatchQueue.main.asyncAfter(deadline:.now()+35){[weak self] in
            if let me=self,me.port==nil && !me.stopping {me.fail()}
        }
    }

    func webView(_ webView:WKWebView, didFinish navigation:WKNavigation!) {
        splash.removeFromSuperview()
    }

    func webView(_ webView: WKWebView, decidePolicyFor action:WKNavigationAction,
                 decisionHandler:@escaping(WKNavigationActionPolicy)->Void) {
        guard let target=action.request.url, target.host=="127.0.0.1",target.port==port,
              target.scheme=="http" else {decisionHandler(.cancel);return}
        if target.path=="/demo/template.zip" {
            decisionHandler(.cancel)
            let save=NSSavePanel()
            save.nameFieldStringValue="Cortex-MNI152-DICOM.zip"
            save.beginSheetModal(for:window){answer in
                if answer == .OK,let target=save.url,let base=Bundle.main.resourceURL {
                    do {
                        let data=try Data(contentsOf:base.appendingPathComponent("cortex/demo/template.zip"))
                        try data.write(to:target,options:.atomic)
                    } catch {
                        let alert=NSAlert()
                        alert.messageText="The template could not be saved."
                        alert.runModal()
                    }
                }
            }
            return
        }
        decisionHandler(target.path=="/" ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?)->Void) {
        guard frame.isMainFrame,frame.securityOrigin.host=="127.0.0.1",
              frame.securityOrigin.port==port else {completionHandler(nil);return}
        let panel=NSOpenPanel()
        panel.canChooseFiles = !parameters.allowsDirectories
        panel.canChooseDirectories=parameters.allowsDirectories
        panel.allowsMultipleSelection=parameters.allowsMultipleSelection
        panel.resolvesAliases=false
        panel.beginSheetModal(for:window) {result in completionHandler(result == .OK ? panel.urls : nil)}
    }

    func webViewWebContentProcessDidTerminate(_ webView:WKWebView) {
        // A reload opens only the public template. No scan is persisted.
        webView.reloadFromOrigin()
    }

    func fail() {
        if stopping { return }
        stopping=true
        let alert=NSAlert()
        alert.messageText="Cortex could not start."
        alert.informativeText="Reopen the complete application on an Apple silicon Mac. The local runtime and application resources must stay together."
        alert.runModal()
        NSApp.terminate(nil)
    }
    func windowWillClose(_ notification:Notification){NSApp.terminate(nil)}
    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication)->Bool { true }
    func applicationWillTerminate(_ notice:Notification) {
        stopping=true
        if let task=server,task.isRunning {task.terminate()}
    }
}

@main
struct CortexMain {
    @MainActor static func main() {
        let application=NSApplication.shared
        let workspace=Workspace()
        application.delegate=workspace
        withExtendedLifetime(workspace) { application.run() }
    }
}
