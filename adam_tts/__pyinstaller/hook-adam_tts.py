# ruff: noqa: N999  # PyInstaller requires the hook-<module>.py filename.
from PyInstaller.utils.hooks import collect_data_files

datas = collect_data_files("adam_tts")
