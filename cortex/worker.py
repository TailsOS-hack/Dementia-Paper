"""Single-case worker. Read anonymous bytes from a pipe, exit after one result."""
import os
import sys
import json
from pathlib import Path
import warnings

if __package__ in ('',None):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def send(**msg):
    sys.stdout.buffer.write(json.dumps(msg,ensure_ascii=True).encode()+b'\n')
    sys.stdout.buffer.flush()


def main():
    from cortex.dicom_io import DicomError,SeriesSelectionRequired,MAX_ARCHIVE
    from cortex.scene import build
    warnings.simplefilter('ignore')
    which=sys.argv[1] if len(sys.argv)>1 else None
    payload=sys.stdin.buffer.read(MAX_ARCHIVE+1)
    if len(payload)>MAX_ARCHIVE or not payload:
        send(error='Select a nonempty DICOM file or series up to 512 MiB.')
        return
    def update(label,step):
        send(message=label,percent=step)
    try:
        scene=build(payload,which,update)
    except SeriesSelectionRequired as exc:
        from cortex.series_menu import choices
        try:
            send(choices=choices(payload,exc.choices))
        except DicomError as error:
            send(error=str(error))
        return
    except DicomError as exc:
        send(error=str(exc))
        return
    except Exception:
        send(error='Unable to process this series. Check the T1 acquisition and local model files.')
        return
    send(bytes=len(scene))
    sys.stdout.buffer.write(scene)
    sys.stdout.buffer.flush()


if __name__=='__main__':
    main()
