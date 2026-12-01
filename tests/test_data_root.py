"""The data folder (footage, results, intermediate chunks, training frames) can live outside the project folder."""
import os

from src import paths


def test_default_is_the_application_folder(monkeypatch, tmp_path):
    monkeypatch.delenv(paths.DATA_ROOT_ENV, raising=False)
    monkeypatch.setattr(paths, "app_root", lambda: str(tmp_path))
    assert paths.data_root() == str(tmp_path) and paths.data_dir("output", "a.mp4") == str(tmp_path / "output" / "a.mp4")


def test_environment_variable_and_local_file(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "app_root", lambda: str(tmp_path / "app"))
    os.makedirs(tmp_path / "app" / "config")
    (tmp_path / "app" / "config" / "data_root.txt").write_text(str(tmp_path / "from_file") + "\nsecond line is ignored\n", encoding="utf-8")
    monkeypatch.delenv(paths.DATA_ROOT_ENV, raising=False)
    assert paths.data_root() == str(tmp_path / "from_file")
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path / "from_env"))            # the variable wins over the file
    assert paths.data_root() == str(tmp_path / "from_env")
    assert paths.data_dir("temp") == str(tmp_path / "from_env" / "temp")


def test_worker_and_app_use_the_data_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path / "d"))
    from src.app.job_runner import job_dir_for_video
    assert job_dir_for_video("", r"C:\x\clip.mp4", "abcdef0123456789").startswith(str(tmp_path / "d" / "temp"))
    assert job_dir_for_video(str(tmp_path / "w"), r"C:\x\clip.mp4", "abcdef0123456789").startswith(str(tmp_path / "w"))
    import censor_video
    a = censor_video.build_parser().parse_args(["v.mp4"]) if hasattr(censor_video, "build_parser") else None
    if a is not None:
        assert a.work_dir == str(tmp_path / "d" / "temp")
