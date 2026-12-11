# This file tests the dataset assembly: repeatable seeds, one independent random
# stream per entry, up-front checking of every setting, the required size mode
# that says whether a drawn value is a diameter or a volume, the derived area and
# volume columns, the object ids and the optional shuffle. Each test triggers the
# behaviour through generate_dataset itself rather than calling a helper. A
# "seed" is a whole number that makes the random draws repeat exactly.

import dataclasses
import json
import math

import numpy
import pytest

from synthetic_data_generation import dataset
from synthetic_data_generation import entries as entries_module
from synthetic_data_generation import sampling


def gaussian(class_name, count, mean=100.0, stdev=1.0):
    """Return a Gaussian entry dictionary."""
    return {"class": class_name, "distribution": "gaussian", "N": count, "mean": mean, "stdev": stdev}


def three_entries(first_mean):
    """Return the Gaussian, gamma and gev entries used to prove stream independence."""
    return [
        gaussian("A", 200, first_mean, 5.0),
        {"class": "B", "distribution": "gamma", "N": 30, "shape": 2.0, "scale": 3.0},
        {"class": "C", "distribution": "gev", "N": 30, "shape": 0.1, "loc": 50.0, "scale": 5.0},
    ]


def diameters_of(result, class_name):
    """Return the diameters of one class's rows, ordered by their object id counter."""
    pairs = []
    for row in result.rows:
        if row.feature_label == class_name:
            pairs.append((row.object_id, row.equivalent_diameter_um))
    pairs.sort()
    return [diameter for _identifier, diameter in pairs]


def object_ids(result):
    """Return the object ids in row order."""
    return [row.object_id for row in result.rows]


def abc_entries():
    """Return entries A(3), B(2), A(2) as dictionaries."""
    return [gaussian("A", 3), gaussian("B", 2), gaussian("A", 2)]


def test_same_seed_gives_equal_rows_and_other_seed_other_diameters():
    """Two runs with one seed match exactly; a different seed changes the diameters."""
    first = dataset.generate_dataset(three_entries(1), size_mode="diameter", seed=7, shuffle=True)
    second = dataset.generate_dataset(three_entries(1), size_mode="diameter", seed=7, shuffle=True)
    other = dataset.generate_dataset(three_entries(1), size_mode="diameter", seed=8, shuffle=True)
    assert first.rows == second.rows
    assert diameters_of(first, "A") != diameters_of(other, "A")


def test_changing_entry_zero_leaves_other_entries_and_shuffle_order_unchanged():
    """Mean 1 to 2 on entry 0 moves only entry 0's diameters; the id order of the shuffle stays."""
    before = dataset.generate_dataset(three_entries(1), size_mode="diameter", seed=42, shuffle=True)
    after = dataset.generate_dataset(three_entries(2), size_mode="diameter", seed=42, shuffle=True)
    assert diameters_of(before, "A") != diameters_of(after, "A")
    assert diameters_of(before, "B") == diameters_of(after, "B")
    assert diameters_of(before, "C") == diameters_of(after, "C")
    assert object_ids(before) == object_ids(after)


def test_shuffle_flag_does_not_move_entry_streams():
    """Turning the shuffle on or off keeps every entry's diameters the same."""
    plain = dataset.generate_dataset(three_entries(1), size_mode="diameter", seed=5, shuffle=False)
    shuffled = dataset.generate_dataset(three_entries(1), size_mode="diameter", seed=5, shuffle=True)
    for class_name in ("A", "B", "C"):
        assert diameters_of(plain, class_name) == diameters_of(shuffled, class_name)


def test_no_seed_records_a_seed_that_replays_the_run():
    """Without a seed the result holds a 64-bit seed, and passing it back gives the same rows."""
    result = dataset.generate_dataset(three_entries(1), size_mode="diameter")
    assert type(result.seed) is int
    assert 0 <= result.seed < 2**64
    replay = dataset.generate_dataset(three_entries(1), size_mode="diameter", seed=result.seed)
    assert replay.rows == result.rows


def test_defaults_come_from_the_module_constants():
    """Omitted settings use the constants, and the impossible window reports the 100,000 cap."""
    result = dataset.generate_dataset([gaussian("A", 2)], size_mode="diameter", seed=1)
    assert result.max_attempts == dataset.DEFAULT_MAX_ATTEMPTS == 100000
    assert result.shuffle is False
    assert result.threshold_lower is None
    assert result.threshold_upper is None
    with pytest.raises(sampling.SamplingError) as error:
        dataset.generate_dataset(
            [gaussian("A", 1, 10.0, 1.0)], size_mode="diameter", threshold_lower=500, threshold_upper=600, seed=1
        )
    assert "max_attempts 100000" in str(error.value)


def test_result_records_inputs_counts_and_source():
    """The result carries the settings used, per-class counts and how the entries were given."""
    entries = abc_entries()
    from_list = dataset.generate_dataset(
        entries, size_mode="diameter", threshold_lower=1, threshold_upper=1000.5, seed=3, max_attempts=50
    )
    assert from_list.input_source == "list"
    assert from_list.threshold_lower == 1.0
    assert from_list.threshold_upper == 1000.5
    assert from_list.seed == 3
    assert from_list.max_attempts == 50
    counts = [(item.label, item.class_name, item.count) for item in from_list.class_counts]
    assert counts == [("C1", "A", 5), ("C2", "B", 2)]
    assert len(from_list.entries) == 3
    from_text = dataset.generate_dataset(json.dumps(entries), size_mode="diameter", seed=3)
    assert from_text.input_source == "text"
    assert from_text.rows == dataset.generate_dataset(entries, size_mode="diameter", seed=3).rows
    with pytest.raises(AttributeError):
        from_text.seed = 4


def test_seed_is_rejected_with_the_validator_message():
    """Negative, boolean, float and string seeds fail with the shared message and no result."""
    for bad_seed in (-1, True, 1.5, "1"):
        with pytest.raises(ValueError) as error:
            dataset.generate_dataset([gaussian("A", 1)], size_mode="diameter", seed=bad_seed)
        with pytest.raises(ValueError) as direct:
            dataset.validate_seed(bad_seed)
        assert str(error.value) == str(direct.value)
        assert "seed must be a whole number of 0 or more" in str(error.value)


def test_max_attempts_is_rejected_with_the_validator_message():
    """Zero, boolean and float attempt caps fail before any draw."""
    for bad_cap in (0, True, 2.5):
        with pytest.raises(ValueError) as error:
            dataset.generate_dataset([gaussian("A", 1)], size_mode="diameter", max_attempts=bad_cap)
        with pytest.raises(ValueError) as direct:
            dataset.validate_max_attempts(bad_cap)
        assert str(error.value) == str(direct.value)
        assert "max_attempts must be a whole number of 1 or more" in str(error.value)


def test_shuffle_must_be_exactly_true_or_false():
    """The numbers 0 and 1 and strings are not accepted as shuffle values."""
    for bad_shuffle in (1, 0, "yes"):
        with pytest.raises(ValueError) as error:
            dataset.generate_dataset([gaussian("A", 1)], size_mode="diameter", shuffle=bad_shuffle)
        with pytest.raises(ValueError) as direct:
            dataset.validate_shuffle(bad_shuffle)
        assert str(error.value) == str(direct.value)
        assert "shuffle must be True or False" in str(error.value)
    assert dataset.validate_shuffle(True) is True
    assert dataset.validate_shuffle(False) is False


def test_boolean_threshold_is_rejected():
    """A boolean threshold is refused with the sampling module's threshold message."""
    with pytest.raises(ValueError) as error:
        dataset.generate_dataset([gaussian("A", 1)], size_mode="diameter", threshold_lower=True)
    with pytest.raises(ValueError) as direct:
        sampling.validate_thresholds(True, None)
    assert str(error.value) == str(direct.value)


def test_invalid_entry_message_matches_parse_entries():
    """A list with a bad second entry gives the same message as the equal JSON text."""
    bad_list = [gaussian("A", 1), gaussian("B", 0)]
    with pytest.raises(ValueError) as from_text:
        entries_module.parse_entries(json.dumps(bad_list))
    with pytest.raises(ValueError) as from_list:
        dataset.generate_dataset(bad_list, size_mode="diameter", seed=1)
    assert str(from_list.value) == str(from_text.value)
    assert "entry 2" in str(from_list.value)


def test_inverted_and_bad_thresholds_raise_the_threshold_message_not_the_sampling_error():
    """Bad windows fail up front; an inverted window would otherwise exhaust the attempt cap."""
    cases = [(10, 5), (None, float("inf")), (-1, None)]
    for lower, upper in cases:
        with pytest.raises(ValueError) as error:
            dataset.generate_dataset(
                [gaussian("A", 5, 7.0, 1.0)],
                size_mode="diameter",
                threshold_lower=lower,
                threshold_upper=upper,
                seed=1,
                max_attempts=3,
            )
        assert not isinstance(error.value, sampling.SamplingError)
        with pytest.raises(ValueError) as direct:
            sampling.validate_thresholds(lower, upper)
        assert str(error.value) == str(direct.value)


def test_validation_happens_before_any_stream_is_spawned(monkeypatch):
    """A bad setting must fail before the seed sequence is created or the sampler runs."""
    calls = []

    def record_draw(entry, rng, lower, upper, max_attempts, entry_number, *, size_mode):
        """Record that a draw happened and return a placeholder."""
        calls.append(entry_number)
        return [1.0]

    monkeypatch.setattr(sampling, "draw_entry_values", record_draw)
    with pytest.raises(ValueError):
        dataset.generate_dataset([gaussian("A", 1)], size_mode="diameter", shuffle="yes")
    with pytest.raises(ValueError):
        dataset.generate_dataset([gaussian("A", 1)], size_mode="diameter", threshold_lower=3, threshold_upper=2)
    assert calls == []


def test_columns_labels_and_derived_values():
    """Columns are exactly the five names; area and volume are recomputed from each diameter."""
    entries = [gaussian("IN738", 20, 50.0, 5.0), gaussian('Contaminant "A", é', 20, 20.0, 2.0)]
    result = dataset.generate_dataset(entries, size_mode="diameter", seed=9)
    assert result.columns == (
        "feature_label",
        "object_id",
        "contour_area_um2",
        "equivalent_diameter_um",
        "volume_um3",
    )
    labels = [row.feature_label for row in result.rows]
    assert labels == ["IN738"] * 20 + ['Contaminant "A", é'] * 20
    for row in result.rows:
        diameter = row.equivalent_diameter_um
        assert row.contour_area_um2 == math.pi * diameter**2 / 4
        assert row.volume_um3 == math.pi * diameter**3 / 6
        for value in (row.contour_area_um2, row.equivalent_diameter_um, row.volume_um3):
            assert type(value) is float
    assert not hasattr(result.rows[0], "lot")
    assert not hasattr(result.rows[0], "source_feature_id")


def test_derivation_matches_the_worked_example():
    """A diameter of 10 gives an area of 78.5398 and a volume of 523.5988."""
    row = dataset.derive_row("A", "C1_o00001", 10.0, "diameter")
    assert round(row.contour_area_um2, 4) == 78.5398
    assert round(row.volume_um3, 4) == 523.5988


def test_ids_continue_the_class_counter_across_entries():
    """Entries A(3), B(2), A(2) without shuffle give the ids in entry order, with no lot prefix."""
    result = dataset.generate_dataset(abc_entries(), size_mode="diameter", seed=1)
    assert object_ids(result) == [
        "C1_o00001",
        "C1_o00002",
        "C1_o00003",
        "C2_o00001",
        "C2_o00002",
        "C1_o00004",
        "C1_o00005",
    ]


def test_shuffle_permutes_rows_but_keeps_ids_with_their_diameters():
    """Shuffled rows change order, repeat per seed, and keep each id's diameter."""
    plain = dataset.generate_dataset(abc_entries(), size_mode="diameter", seed=11, shuffle=False)
    shuffled = dataset.generate_dataset(abc_entries(), size_mode="diameter", seed=11, shuffle=True)
    again = dataset.generate_dataset(abc_entries(), size_mode="diameter", seed=11, shuffle=True)
    assert object_ids(shuffled) != object_ids(plain)
    assert shuffled.rows == again.rows
    plain_pairs = {(row.object_id, row.equivalent_diameter_um) for row in plain.rows}
    shuffled_pairs = {(row.object_id, row.equivalent_diameter_um) for row in shuffled.rows}
    assert shuffled_pairs == plain_pairs
    assert len(shuffled.rows) == 7


def test_recorded_entries_cannot_be_edited():
    """Assigning into a recorded entry raises TypeError and leaves the recorded value as drawn."""
    result = dataset.generate_dataset([gaussian("A", 2, 1.0, 1.0)], size_mode="diameter", seed=1)
    with pytest.raises(TypeError):
        result.entries[0]["mean"] = 2.0
    with pytest.raises(TypeError):
        del result.entries[0]["N"]
    assert result.entries[0]["mean"] == 1.0
    assert result.entries[0]["N"] == 2
    assert dict(result.entries[0]) == gaussian("A", 2, 1.0, 1.0)


def test_huge_diameter_raises_one_named_error_and_no_result():
    """A finite diameter whose area or volume overflows gives a SamplingError naming entry, class and diameter."""
    # 1e200 makes the power raise OverflowError; 5.5e102 cubes to a finite value
    # whose product with pi silently becomes infinity. Both must be reported.
    for mean in (1e200, 5.5e102):
        entries = [gaussian("A", 2), gaussian("Big class", 1, mean, 1.0)]
        result = None
        with pytest.raises(sampling.SamplingError) as error:
            result = dataset.generate_dataset(entries, size_mode="diameter", seed=1)
        assert result is None
        message = str(error.value)
        assert "entry 2" in message
        assert "'Big class'" in message
        assert repr(mean) in message
        assert not isinstance(error.value, OverflowError)


def test_counter_widens_past_five_digits():
    """One class of 100,000 particles ends at C1_o100000 with every id distinct."""
    result = dataset.generate_dataset([gaussian("A", 100000, 100.0, 1.0)], size_mode="diameter", seed=2)
    identifiers = object_ids(result)
    assert identifiers[0] == "C1_o00001"
    assert identifiers[99998] == "C1_o99999"
    assert identifiers[-1] == "C1_o100000"
    assert len(set(identifiers)) == 100000


def test_entry_streams_and_the_shuffle_follow_the_documented_seed_recipe():
    """Child i of SeedSequence(seed).spawn(entries + 1) draws entry i, and the last child shuffles."""
    entry_list = three_entries(1)
    checked = entries_module.validate_entries(entry_list)
    plain = dataset.generate_dataset(entry_list, size_mode="diameter", seed=21)
    shuffled = dataset.generate_dataset(entry_list, size_mode="diameter", seed=21, shuffle=True)
    children = numpy.random.SeedSequence(21).spawn(len(checked) + 1)
    # Drawing each entry by hand with its own child shows which child serves
    # which entry; a reversed or shared mapping gives other diameters.
    expected = []
    for position, entry in enumerate(checked):
        generator = numpy.random.default_rng(children[position])
        expected.extend(
            sampling.draw_entry_values(
                entry,
                generator,
                None,
                None,
                dataset.DEFAULT_MAX_ATTEMPTS,
                position + 1,
                size_mode="diameter",
            )
        )
    assert [row.equivalent_diameter_um for row in plain.rows] == expected
    order = numpy.random.default_rng(children[-1]).permutation(len(plain.rows))
    expected_ids = []
    for position in order:
        expected_ids.append(plain.rows[int(position)].object_id)
    assert object_ids(shuffled) == expected_ids


def test_changing_the_last_entry_leaves_the_shuffle_order_unchanged():
    """A new gev loc changes only that entry; the shuffled id order uses its own stream."""
    before_entries = three_entries(1)
    after_entries = three_entries(1)
    after_entries[2]["loc"] = 60.0
    before = dataset.generate_dataset(before_entries, size_mode="diameter", seed=42, shuffle=True)
    after = dataset.generate_dataset(after_entries, size_mode="diameter", seed=42, shuffle=True)
    assert diameters_of(before, "C") != diameters_of(after, "C")
    assert diameters_of(before, "A") == diameters_of(after, "A")
    assert diameters_of(before, "B") == diameters_of(after, "B")
    assert object_ids(before) == object_ids(after)


def test_class_numbers_follow_first_appearance_not_name_order():
    """Entries Z(2), A(1), Z(1) make Z class C1 although A sorts first."""
    entry_list = [gaussian("Z", 2), gaussian("A", 1), gaussian("Z", 1)]
    result = dataset.generate_dataset(entry_list, size_mode="diameter", seed=4)
    assert object_ids(result) == ["C1_o00001", "C1_o00002", "C2_o00001", "C1_o00003"]
    assert [row.feature_label for row in result.rows] == ["Z", "Z", "A", "Z"]
    counts = [(item.label, item.class_name, item.count) for item in result.class_counts]
    assert counts == [("C1", "Z", 3), ("C2", "A", 1)]


def test_row_fields_are_the_result_columns_in_order():
    """Each row holds exactly the five column values, in the column order the result reports."""
    result = dataset.generate_dataset([gaussian("A", 1)], size_mode="diameter", seed=6)
    field_names = [field.name for field in dataclasses.fields(result.rows[0])]
    assert tuple(field_names) == result.columns


def test_size_mode_is_required_and_rejected_before_any_draw(monkeypatch):
    """Omitting size_mode is a TypeError; each bad value gives the validator's ValueError and no draw."""
    calls = []

    def record_draw(entry, rng, lower, upper, max_attempts, entry_number, *, size_mode):
        """Record that a draw happened and return a placeholder."""
        calls.append(size_mode)
        return [1.0]

    monkeypatch.setattr(sampling, "draw_entry_values", record_draw)
    with pytest.raises(TypeError):
        dataset.generate_dataset([gaussian("A", 1)])
    for bad_mode in (None, "DIAMETER", "Volume", "", True, 1):
        with pytest.raises(ValueError) as error:
            dataset.generate_dataset([gaussian("A", 1)], size_mode=bad_mode)
        with pytest.raises(ValueError) as direct:
            dataset.validate_size_mode(bad_mode)
        assert str(error.value) == str(direct.value)
        assert str(error.value).startswith("size_mode must be 'diameter' or 'volume'")
    assert calls == []
    assert dataset.VALID_SIZE_MODES == ("diameter", "volume")
    assert dataset.validate_size_mode("diameter") == "diameter"
    assert dataset.validate_size_mode("volume") == "volume"


def test_diameter_mode_records_the_mode_and_derives_both_columns_exactly():
    """In diameter mode the drawn value is the diameter, and area and volume use the exact formulas."""
    entry_list = [gaussian("A", 30, 50.0, 5.0), gaussian("B", 30, 20.0, 2.0)]
    result = dataset.generate_dataset(entry_list, size_mode="diameter", seed=9)
    assert result.size_mode == "diameter"
    assert len(result.rows) == 60
    for row in result.rows:
        diameter = row.equivalent_diameter_um
        assert row.contour_area_um2 == math.pi * diameter**2 / 4
        assert row.volume_um3 == math.pi * diameter**3 / 6


def test_volume_mode_keeps_the_drawn_value_as_the_volume():
    """In volume mode the drawn value is the volume, and the diameter and area come from it."""
    entry_list = three_entries(1)
    diameter_run = dataset.generate_dataset(entry_list, size_mode="diameter", seed=21)
    volume_run = dataset.generate_dataset(entry_list, size_mode="volume", seed=21)
    assert volume_run.size_mode == "volume"
    assert len(volume_run.rows) == len(diameter_run.rows)
    for diameter_row, volume_row in zip(diameter_run.rows, volume_run.rows):
        # The same draw serves both runs, so the volume run keeps the value the
        # diameter run calls its diameter.
        assert volume_row.volume_um3 == diameter_row.equivalent_diameter_um
        diameter = volume_row.equivalent_diameter_um
        assert volume_row.contour_area_um2 == math.pi * diameter**2 / 4
        assert math.isclose(volume_row.volume_um3, math.pi / 6 * diameter**3, rel_tol=1e-12, abs_tol=0.0)


def test_volume_mode_accepts_a_volume_near_the_largest_float():
    """A finite volume of about 1e308 still gives a finite diameter and area, with no error."""
    result = dataset.generate_dataset([gaussian("Big", 1, 1e308, 1e306)], size_mode="volume", seed=1)
    row = result.rows[0]
    assert math.isfinite(row.equivalent_diameter_um)
    assert math.isfinite(row.contour_area_um2)
    assert row.equivalent_diameter_um > 0
    assert row.contour_area_um2 > 0


def test_volume_mode_compares_the_window_with_volumes():
    """An 800 to 1200 µm³ window keeps every drawn volume, whose diameters are 11.5 to 13.2 µm."""
    entry = gaussian("A", 200, 1000.0, 300.0)
    result = dataset.generate_dataset(
        [entry], size_mode="volume", threshold_lower=800, threshold_upper=1200, seed=1
    )
    assert result.threshold_lower == 800.0
    assert result.threshold_upper == 1200.0
    assert len(result.rows) == 200
    for row in result.rows:
        assert 800 <= row.volume_um3 <= 1200
        assert 11.5 <= row.equivalent_diameter_um <= 13.2
    # The size mode is a run setting, never a per-entry key.
    assert "size_mode" not in result.entries[0]
    assert set(result.entries[0]) == {"class", "distribution", "N", "mean", "stdev"}


def test_unreachable_window_message_names_the_size_mode_and_limit_units():
    """The attempt-cap error names the mode and gives each set limit with the mode's unit."""
    unreachable = [gaussian("A", 1, 10.0, 1.0)]
    with pytest.raises(sampling.SamplingError) as volume_error:
        dataset.generate_dataset(
            unreachable, size_mode="volume", threshold_lower=500, threshold_upper=600, seed=1, max_attempts=50
        )
    volume_text = str(volume_error.value)
    assert "size mode volume" in volume_text
    assert "lower limit 500.0 µm³" in volume_text
    assert "upper limit 600.0 µm³" in volume_text
    for part in ("entry 1", "'A'", "mean 10.0", "stdev 1.0", "max_attempts 50"):
        assert part in volume_text, part
    with pytest.raises(sampling.SamplingError) as diameter_error:
        dataset.generate_dataset(
            unreachable, size_mode="diameter", threshold_lower=500, threshold_upper=600, seed=1, max_attempts=50
        )
    diameter_text = str(diameter_error.value)
    assert "size mode diameter" in diameter_text
    assert "lower limit 500.0 µm" in diameter_text
    assert "upper limit 600.0 µm" in diameter_text
    assert "µm³" not in diameter_text
    for part in ("entry 1", "'A'", "mean 10.0", "stdev 1.0", "max_attempts 50"):
        assert part in diameter_text, part
    with pytest.raises(sampling.SamplingError) as lower_only_error:
        dataset.generate_dataset(unreachable, size_mode="volume", threshold_lower=500, seed=1, max_attempts=50)
    lower_only_text = str(lower_only_error.value)
    assert "lower limit 500.0 µm³" in lower_only_text
    assert "upper limit None" in lower_only_text
    assert "None µm" not in lower_only_text
