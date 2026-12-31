"""Assemble an Apple silicon research application for a single authorized Mac.

Use a fresh, dedicated Python 3.12 venv based on a relocatable CPython build.
Keep all native build output and the application outside the source checkout.
The application contains private model weights and is not for redistribution.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import plistlib
import shutil
import struct
import subprocess
import tempfile
import sys
import platform

ROOT = Path(__file__).resolve().parents[1]
BUILD_FILES = (
    '__init__.py','anatomy.py','geometry.py','inference.py','networks.py',
    'scan.py','cutoff.py','readout.py','map_comparison.py','intervention.py','sensitivity.py','dicom_io.py','series_scope.py','series_menu.py','lossless.py','parcels.py','scene.py','server.py','worker.py',
    'study/__init__.py','study/prepare.py','web/index.html','web/app.css','web/app.js',
    'atlas/LICENSE-SynthSeg.txt','atlas/README.md','atlas/synthseg-2.0.onnx',
    'fine/LICENSE-SynthSeg.txt','fine/README.md','fine/synthseg2pc_only.onnx',
    'demo/reference.gz','demo/template.zip','demo/legacy.gz',
    'weights/release.json','weights/candidate.pt'
)
# Copy only named wheels from a dedicated local environment. No .pth scripts.
PACKAGES = set("""
PIL gdcm.py _gdcm python_gdcm blinker click coloredlogs fast_simplification filelock flask flatbuffers fsspec
functorch google humanfriendly imageio itsdangerous jinja2 lazy_loader markupsafe
mpmath networkx nibabel numpy onnxruntime packaging pillow protobuf pydicom
scikit_image scipy skimage sympy tifffile torch torchgen typing_extensions
typing_extensions.py waitress werkzeug
""".split())


def copy(path,destination):
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,destination)
    shutil.copymode(path,destination)


def icon(folder,out):
    """Encode PNG representations directly in an ICNS container."""
    data=[]
    for scale,tag in ((16,'icp4'),(32,'icp5'),(64,'icp6'),(128,'ic07'),
                      (256,'ic08'),(512,'ic09'),(1024,'ic10')):
        px,retina=(scale//2,'@2x') if scale in (64,1024) else (scale,'')
        png=(folder/f'icon_{px}x{px}{retina}.png').read_bytes()
        if not png.startswith(b'\x89PNG') or struct.unpack('>II',png[16:24])!=(scale,scale):
            raise ValueError('Icon representation mismatch')
        data.append(tag.encode('ascii')+struct.pack('>I',8+len(png))+png)
    out.write_bytes(b'icns'+struct.pack('>I',8+sum(map(len,data)))+b''.join(data))


def runtime(base):
    if base.exists():
        raise FileExistsError('Use a fresh runtime folder')
    python=Path(sys.base_prefix)
    binary=python/'bin/python3.12'
    copy(binary,base/'bin'/binary.name)
    copy(python/'lib/libpython3.12.dylib',base/'lib/libpython3.12.dylib')
    lib=Path('lib/python3.12')
    omit=shutil.ignore_patterns('site-packages','__pycache__','*.pyc','.DS_Store','test','tests',
                                '_tkinter.*','tkinter','turtledemo','idlelib','ensurepip')
    shutil.copytree(python/lib,base/lib,ignore=omit,copy_function=copy)
    packages=lib/'site-packages'
    for pkg in sorted((Path(sys.prefix)/packages).iterdir()):
        name=pkg.name.split('-')[0] if pkg.name.endswith('.dist-info') else pkg.name
        if name not in PACKAGES:
            continue
        dst=base/packages/pkg.name
        if pkg.is_dir():
            # The GDCM wheel also ships standalone tools. Include libraries only.
            extra=[f.name for f in pkg.iterdir() if f.is_file() and not f.suffix] if name=='_gdcm' else []
            shutil.copytree(pkg,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.DS_Store',
                            'tests','test','direct_url.json','*.ipynb',*extra),copy_function=copy)
        else:
            copy(pkg,dst)
    # Numpy imports this support module from its test tree at runtime.
    support=packages/'numpy/_core/tests/_natype.py'
    copy(Path(sys.prefix)/support,base/support)
    test='import sys, pathlib;import torch, numpy.testing, pydicom, nibabel, onnxruntime, fast_simplification, flask, waitress;from skimage.measure import marching_cubes;'
    test+='from pydicom.pixels import get_decoder;from pydicom.uid import JPEGLossless, JPEGLosslessSV1, JPEGLSLossless, JPEG2000Lossless;'
    test+='assert all("gdcm" in get_decoder(uid).available_plugins for uid in [JPEGLossless, JPEGLosslessSV1, JPEGLSLossless, JPEG2000Lossless]);'
    test+='assert pathlib.Path(sys.prefix).resolve()==pathlib.Path(sys.executable).resolve().parents[1]'
    subprocess.run([base/'bin/python3.12','-I','-B','-c',test],check=True)


def native(folder):
    folder.mkdir(parents=True,exist_ok=True)
    command=['swiftc','-swift-version','5','-module-cache-path',folder/'swift-cache',
             '-target','arm64-apple-macos14.0','-O','-framework','AppKit']
    subprocess.run(command+['-parse-as-library','-framework','WebKit',ROOT/'macos/Cortex.swift',
                            '-o',folder/'Cortex'],check=True)
    subprocess.run(command+[ROOT/'macos/Icon.swift','-o',folder/'make-icon'],check=True)
    icons=folder/'Cortex.iconset'
    icons.mkdir(exist_ok=True)
    subprocess.run([folder/'make-icon',icons],check=True)
    icon(icons,folder/'Cortex.icns')


def application(target,tools,node,refresh=False):
    if target.name!='Cortex.app' or target.resolve().is_relative_to(ROOT.parent):
        raise ValueError('Choose a local Cortex.app outside the repository')
    bundle=target/'Contents'
    res=bundle/'Resources'
    if refresh:
        if not (res/'runtime/bin/python3.12').exists() or not (bundle/'Info.plist').exists():
            raise ValueError('No existing build to refresh')
    elif target.exists():
        raise FileExistsError('Use a fresh output path')
    else:
        runtime(res/'runtime')
    subprocess.run([res/'runtime/bin/python3.12','-I','-B','-c',
                    'import gdcm; assert gdcm.Version.GetVersion()=="3.2.6"'],check=True)
    copy(tools/'Cortex',bundle/'MacOS/Cortex')
    copy(tools/'Cortex.icns',res/'Cortex.icns')
    info=dict(CFBundleExecutable='Cortex',CFBundleName='Cortex',CFBundleDisplayName='Cortex',
              CFBundleIdentifier='org.cortex.whv.research',CFBundlePackageType='APPL',
              CFBundleIconFile='Cortex.icns',CFBundleVersion='12',CFBundleShortVersionString='1.8',
              LSMinimumSystemVersion='14.0',NSHighResolutionCapable=True,NSPrincipalClass='NSApplication',
              NSAppTransportSecurity=dict(NSAllowsLocalNetworking=True),
              NSHumanReadableCopyright='Cortex · WHV-P1 · Research use only')
    (bundle/'Info.plist').write_bytes(plistlib.dumps(info))
    notices=['Cortex WHV-P1 • Local research build',
             'Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, '
             'Montreal Neurological Institute, McGill University.',
             'Reference T1 is a modified public ICBM152 population template. See cortex/atlas/README.md.',
             'SynthSeg by Benjamin Billot and colleagues. See cortex/atlas and cortex/fine for notices.',
             'Research training data from Besga et al. https://doi.org/10.5281/zenodo.3935636 (CC BY 4.0). '
             'Images were segmented, normalized and resampled for model fitting. No endorsement implied.',
             'Lossless transfer syntax decoding uses pydicom and python-gdcm 3.2.6.',
             'See runtime/lib/python3.12 for Python and third-party package license files.']
    for package in ('three','three-mesh-bvh','fflate'):
        notices.extend([package,(node/package/'LICENSE').read_text()])
    (res/'CREDITS.txt').write_text('\n\n'.join(notices)+'\n')
    sums=[]
    for path in BUILD_FILES:
        dst=res/'cortex'/path
        copy(ROOT/path,dst)
        sums.append(hashlib.sha256(dst.read_bytes()).hexdigest()+'  '+path)
    (res/'CORTEX-SHA256.txt').write_text('\n'.join(sums)+'\n')
    if any(p.is_symlink() for p in bundle.rglob('*')):
        raise ValueError('Unexpected link in application')
    subprocess.run(['plutil','-lint',bundle/'Info.plist'],check=True)
    subprocess.run([res/'runtime/bin/python3.12','-I','-B',res/'cortex/worker.py'],
                   input=b'',capture_output=True,check=True,timeout=120)
    sign(target)


def sign(target):
    # Finder-managed folders can add custom metadata while codesign is running.
    # Seal a fresh private staging copy, then transfer only our signed executable
    # and the resource envelope. Never touch security attributes on the host.
    with tempfile.TemporaryDirectory(prefix='cortex-build-') as folder:
        stage=Path(folder)/'Cortex.app'
        shutil.copytree(target,stage,copy_function=copy,ignore=shutil.ignore_patterns('_CodeSignature'))
        subprocess.run(['codesign','--force','--sign','-',stage],check=True)
        subprocess.run(['codesign','--verify','--strict',stage],check=True)
        for f in ('Contents/MacOS/Cortex','Contents/_CodeSignature/CodeResources'):
            copy(stage/f,target/f)
    subprocess.run(['codesign','--verify',target],check=True)


if __name__=='__main__':
    if platform.machine()!='arm64' or sys.platform!='darwin' or sys.version_info[:2]!=(3,12):
        raise SystemExit('Use Apple silicon, macOS 14 or later and Python 3.12')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app',type=Path)
    parser.add_argument('scratch',type=Path)
    parser.add_argument('--node',type=Path,default=ROOT/'web-src/node_modules')
    parser.add_argument('--refresh',action='store_true',help='Refresh only files in your own existing local build')
    args=parser.parse_args()
    native(args.scratch.resolve())
    application(args.app.resolve(),args.scratch.resolve(),args.node.resolve(),args.refresh)
