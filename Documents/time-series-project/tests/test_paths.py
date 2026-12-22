from concurrent.futures import ThreadPoolExecutor

from ts_forecasting.utils.paths import create_unique_dir, reserve_unique_file


def test_create_unique_dir_adds_suffix_when_name_is_taken(tmp_path):
    names = [create_unique_dir(tmp_path / "runs", "a").name for _ in range(3)]
    assert names == ["a", "a_2", "a_3"]


def test_create_unique_dir_with_simultaneous_callers(tmp_path):
    with ThreadPoolExecutor(max_workers=16) as pool:
        dirs = list(pool.map(lambda _: create_unique_dir(tmp_path, "same"), range(32)))
    assert len(set(dirs)) == 32


def test_reserve_unique_file_never_touches_existing_file(tmp_path):
    original = tmp_path / "out" / "forecast.csv"
    original.parent.mkdir()
    original.write_text("keep me")

    first, second = reserve_unique_file(original), reserve_unique_file(original)

    assert original.read_text() == "keep me"
    assert (first.name, second.name) == ("forecast_2.csv", "forecast_3.csv")


def test_reserve_unique_file_with_simultaneous_callers(tmp_path):
    with ThreadPoolExecutor(max_workers=16) as pool:
        files = list(pool.map(lambda _: reserve_unique_file(tmp_path / "x.json"),
                              range(32)))
    assert len(set(files)) == 32
