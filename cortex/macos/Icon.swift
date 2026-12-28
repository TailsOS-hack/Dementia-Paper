import Foundation
import AppKit

let folder = URL(fileURLWithPath:CommandLine.arguments[1])
let shape = """
<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 40 40">
<defs>
<linearGradient id="a" x1="0" y1="0" x2=".7" y2="1"><stop stop-color="#204452"/><stop offset="1" stop-color="#0b131e"/></linearGradient>
<linearGradient id="b" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#b4fff2"/><stop offset="1" stop-color="#4dd6b9"/></linearGradient>
</defs>
<rect x="2.5" y="2.5" width="35" height="35" rx="8.3" fill="url(#a)" stroke="#416070" stroke-width=".32"/>
<g transform="translate(4.8,5.4) scale(.76)" fill="none" stroke="url(#b)" stroke-width="2.15" stroke-linecap="round">
<path d="M18 32c-4 4-11 1-11-4-5-2-5-10-1-13-1-6 4-9 7-9 2-5 7-3 7 1v26c-1 4-6 4-7 1M22 33c3 3 10 1 10-5 6-3 6-10 2-13 1-5-3-9-7-9-2-5-6-3-7 1M6 15c4-2 8 0 8 5M34 15c-3-1-7 0-7 4m-15 6c4-1 8 1 8 5m8-4c-4 0-8-2-8-6M13 6c2 1 2 3 2 4m12-4c-2 2-2 3-2 4"/>
</g></svg>
"""
let icon = NSImage(data:Data(shape.utf8))!
for width in [16,32,128,256,512] {
    for scale in [1,2] {
        let px=width*scale
        let raw=NSBitmapImageRep(bitmapDataPlanes:nil,pixelsWide:px,pixelsHigh:px,bitsPerSample:8,
            samplesPerPixel:4,hasAlpha:true,isPlanar:false,colorSpaceName:.deviceRGB,bytesPerRow:0,bitsPerPixel:0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current=NSGraphicsContext(bitmapImageRep:raw)
        icon.draw(in:NSRect(x:0,y:0,width:px,height:px))
        NSGraphicsContext.restoreGraphicsState()
        let file="icon_\(width)x\(width)"+(scale==2 ? "@2x":"")+".png"
        try raw.representation(using:.png,properties:[:])!.write(to:folder.appendingPathComponent(file))
    }
}
