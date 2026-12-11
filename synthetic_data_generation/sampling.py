# This file draws the random particle sizes for one entry. The run's size mode
# says what a drawn value is and what the sieve limits are in: an equivalent
# diameter in micrometres (µm) or a sphere volume in cubic micrometres (µm³). It
# builds the entry's distribution (Gaussian, gamma or GEV, the generalised
# extreme value distribution) from SciPy, draws one size at a time and accepts a
# size only when it is a finite number above zero and inside the optional sieve
# window; any other draw is rejected and redrawn. A "sieve" is a pair of size limits (lower and upper,
# both inclusive) that every entry shares. The window truncates each distribution
# but never changes the count: every entry still yields exactly N sizes. Drawing
# one size at a time keeps the
# rule easy to read; speed is not a goal. If the window leaves almost no chance
# of an accepted size, the loop gives up after a fixed number of consecutive tries
# and raises SamplingError instead of running forever; that message names the size
# mode and gives each set limit with its unit.

import math

from scipy import stats

from synthetic_data_generation import entries

# The unit of a drawn value and of the sieve limits, for each size mode: a
# diameter is in micrometres and a volume in cubic micrometres.
SIZE_UNITS = {"diameter": "µm", "volume": "µm³"}


class SamplingError(RuntimeError):
    """Raised when a particle size cannot be drawn within the allowed number of attempts."""


def validate_thresholds(threshold_lower, threshold_upper):
    """Check the optional sieve limits and return them as (lower, upper), each a float or None."""
    lower = None
    upper = None
    if threshold_lower is not None:
        lower = entries.convert_parameter("threshold_lower", threshold_lower, "sieve limits")
        if lower < 0:
            raise ValueError(f"threshold_lower must be 0 or more, not {threshold_lower!r}")
    if threshold_upper is not None:
        upper = entries.convert_parameter("threshold_upper", threshold_upper, "sieve limits")
        if upper <= 0:
            raise ValueError(f"threshold_upper must be above 0, not {threshold_upper!r}")
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError(
            f"threshold_lower must be below threshold_upper, got {threshold_lower!r} and {threshold_upper!r}"
        )
    return lower, upper


def is_inside_window(value, lower, upper):
    """Return True when value lies in the sieve window; both limits are inclusive and either may be None."""
    if lower is not None and value < lower:
        return False
    if upper is not None and value > upper:
        return False
    return True


def build_distribution(entry):
    """Return the frozen SciPy distribution (fixed parameters) described by a checked entry."""
    distribution = entry["distribution"]
    if distribution == "gaussian":
        return stats.norm(loc=entry["mean"], scale=entry["stdev"])
    if distribution == "gamma":
        # SciPy's "scale" is the spread (1 / rate), the same meaning as the entry's "scale".
        return stats.gamma(a=entry["shape"], scale=entry["scale"])
    if distribution == "gev":
        # SciPy's shape c has the opposite sign to the textbook shape used in entries.
        return stats.genextreme(c=-entry["shape"], loc=entry["loc"], scale=entry["scale"])
    raise ValueError(f"unknown distribution {distribution!r}")


def describe_limit(value, unit):
    """Return one sieve limit as text with its unit, or the word None when the limit is not set."""
    if value is None:
        return "None"
    return f"{value!r} {unit}"


def describe_window(lower, upper, size_mode):
    """Return the size mode and the sieve window as text for error messages, each set limit with its unit."""
    unit = SIZE_UNITS[size_mode]
    return (
        f"size mode {size_mode}, lower limit {describe_limit(lower, unit)}, "
        f"upper limit {describe_limit(upper, unit)}"
    )


def describe_entry(entry, entry_number, lower, upper, max_attempts, size_mode):
    """Return the entry's number, class, distribution, parameters, window and cap as text."""
    parts = [f"entry {entry_number}", f"class {entry['class']!r}", f"distribution {entry['distribution']}"]
    for key, value in entry.items():
        if key not in ("class", "distribution", "N"):
            parts.append(f"{key} {value!r}")
    parts.append(describe_window(lower, upper, size_mode))
    parts.append(f"max_attempts {max_attempts}")
    return ", ".join(parts)


def draw_one_value(frozen_distribution, rng, lower, upper, max_attempts):
    """Draw until one value is finite, above zero and inside the window; return None if the cap is hit."""
    for _attempt in range(max_attempts):
        value = float(frozen_distribution.rvs(random_state=rng))
        if math.isfinite(value) and value > 0 and is_inside_window(value, lower, upper):
            return value
    return None


def draw_entry_values(entry, rng, lower, upper, max_attempts, entry_number, *, size_mode):
    """Return exactly entry['N'] accepted sizes as Python floats, drawn with the given random generator.

    Each size is a diameter in micrometres (µm) or a volume in cubic micrometres
    (µm³), as size_mode says, and the sieve limits are in that same quantity. The
    attempt cap counts consecutive draws for one particle, so it restarts after
    each accepted value. Exhausting it raises SamplingError naming the entry, the
    size mode and each set limit with its unit.
    """
    frozen_distribution = build_distribution(entry)
    values = []
    for _particle in range(entry["N"]):
        value = draw_one_value(frozen_distribution, rng, lower, upper, max_attempts)
        if value is None:
            raise SamplingError(
                "could not draw a particle size within the attempt cap: "
                + describe_entry(entry, entry_number, lower, upper, max_attempts, size_mode)
            )
        values.append(value)
    return values
