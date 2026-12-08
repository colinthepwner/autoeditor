# pyinstaller spec, run it through build_windows.ps1. two exes sharing one folder:
# AutoEditor.exe (the gui, no console) and autoeditor-cli.exe (editor.py, the gui
# runs it hidden for every edit and it works on its own from a terminal too)
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = (collect_data_files("silero_vad") + collect_data_files("faster_whisper")
         + collect_data_files("_sounddevice_data"))
bins = collect_dynamic_libs("ctranslate2") + collect_dynamic_libs("onnxruntime")
# none of these get used and torch/scipy drag them in
skip = ["matplotlib", "tkinter", "IPython", "pandas", "librosa", "numba", "llvmlite", "torchaudio",
        "torchvision", "PyQt5", "PyQt6", "sklearn", "jupyter", "notebook", "pytest",
        "cv2", "imageio", "imageio_ffmpeg"]   # each ships its own ffmpeg, we use the one in ffmpeg\


def an(script):
    return Analysis([script], pathex=["."], binaries=bins, datas=datas,
                    hiddenimports=["captions", "pacing", "music", "calibrate", "editor"],
                    excludes=skip, noarchive=False)


gui_a = an("AutoEditor.pyw")
cli_a = an("editor.py")

gui_exe = EXE(PYZ(gui_a.pure), gui_a.scripts, [], exclude_binaries=True, name="AutoEditor",
              console=False, icon="build/app.ico", upx=False)
cli_exe = EXE(PYZ(cli_a.pure), cli_a.scripts, [], exclude_binaries=True, name="autoeditor-cli",
              console=True, icon="build/app.ico", upx=False)

COLLECT(gui_exe, gui_a.binaries, gui_a.datas, cli_exe, cli_a.binaries, cli_a.datas,
        name="AutoEditor", upx=False)
