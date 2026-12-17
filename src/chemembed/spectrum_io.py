"""Read MSP and MGF spectra for single-file annotation."""

import math
import re
from itertools import chain

import pandas as pd
from rdkit import Chem


class SpectrumInputError(ValueError):
    """An input spectrum cannot be scored with the selected model."""


ADDUCTS = {"+": "[M+H]+", "-": "[M-H]-"}
FIELDS = {
    "precursormz": "precursor", "pepmass": "precursor",
    "precursortype": "adduct", "ion": "adduct", "iontype": "adduct",
    "adducttype": "adduct", "ionmode": "polarity",
    "num peaks": "numpeaks", "smiles": "smile", "peakid": "featureid", "xcms groupid (grpid)": "groupid",
}


def _key(text):
    key = text.strip().lower().replace("_", "")
    return FIELDS.get(key, key)


def _identifier(fields):
    for key in ("featureid", "groupid", "spectrumid", "db#", "scans", "title", "name"):
        if fields.get(key):
            return fields[key]


def _record_error(number, fields, message):
    label = _identifier(fields) or fields.get("smile")
    context = f"record {number}" + (f" ({label})" if label else "")
    return SpectrumInputError(f"{context}: {message}")


def _blocks(lines, mgf):
    """Yield headers and peak lines, keeping file-level MGF ion defaults separate."""
    defaults = {}
    fields = {}
    peaks = []
    opened = False
    number = 1
    for line in lines:
        if not line:
            if not mgf and (peaks or 'numpeaks' in fields):
                yield number, fields, peaks
                number += 1
                fields, peaks = {}, []
            continue
        if mgf and line.upper() in ("BEGIN IONS", "END IONS"):
            if line.upper() == "BEGIN IONS":
                if opened:
                    raise _record_error(number, fields, "missing END IONS")
                opened = True
                fields, peaks = {}, []
            else:
                if not opened:
                    raise _record_error(number, fields, "unexpected END IONS")
                yield number, {**defaults, **fields}, peaks
                number += 1
                opened = False
            continue
        separator = "=" if mgf else ":"
        if line[0] not in ".+-0123456789" and separator in line:
            key, value = line.split(separator, 1)
            key, value = _key(key), value.strip()
            if key == "adduct":
                value = value.upper().replace(" ", "")
                value = {"M+H": "[M+H]+", "M+H+": "[M+H]+",
                         "M-H": "[M-H]-", "M-H-": "[M-H]-"}.get(value, value)
            if mgf and not opened:
                if key in ("adduct", "charge", "polarity"):
                    defaults[key] = value
                continue
            if not mgf and key in ("name", "smile") and (peaks or key in fields):
                yield number, fields, peaks
                number += 1
                fields, peaks = {}, []
            if key == "precursor":
                fields.setdefault(key, []).append(value)
                continue
            if key in ("adduct", "charge", "polarity") and key in fields and fields[key] != value:
                raise _record_error(number, fields, f"conflicting {key} fields")
            fields[key] = value
        elif mgf and not opened:
            raise _record_error(number, {}, "expected BEGIN IONS")
        else:
            peaks.append(line)
    if mgf and opened:
        raise _record_error(number, fields, "missing END IONS")
    if not mgf and (fields or peaks):
        yield number, fields, peaks


def _ion(fields, selected, assume):
    adduct = fields.get("adduct")
    if adduct:
        if adduct == "[M+H]+":
            sign = "+"
        elif adduct == "[M-H]-":
            sign = "-"
        else:
            raise ValueError(f"unsupported adduct {adduct}")
        if selected and sign != selected:
            raise ValueError(f"{ADDUCTS[sign]} conflicts with the selected {ADDUCTS[selected]} model")
    elif assume and selected:
        sign = selected
    else:
        raise ValueError("missing adduct")
    polarity = fields.get("polarity", "").lower()
    if polarity and polarity not in ({"+", "p", "pos", "positive"} if sign == "+" else {"-", "n", "neg", "negative"}):
        raise ValueError(f"polarity {polarity} conflicts with {ADDUCTS[sign]}")
    charge = fields.get("charge", "")
    if charge and charge not in ("1", sign, sign + "1", "1" + sign):
        raise ValueError(f"charge {charge} is incompatible with {ADDUCTS[sign]}")
    return ADDUCTS[sign]


def _precursor_mz(value, mgf):
    mass = value.split()
    if not mass:
        raise ValueError("missing precursor m/z")
    precursor = float(mass[0])
    if not math.isfinite(precursor) or precursor <= 0:
        raise ValueError("precursor m/z must be finite and positive")
    if len(mass) > (2 if mgf else 1):
        raise ValueError("invalid precursor m/z field")
    return precursor


def _spectrum(fields, peak_lines, mgf, with_smiles, selected, assume, number):
    masses = {_precursor_mz(value, mgf) for value in fields.get("precursor", [])}
    if not masses:
        raise ValueError("missing precursor m/z")
    if len(masses) > 1:
        raise ValueError("conflicting precursor fields")
    precursor = masses.pop()
    adduct = _ion(fields, selected, mgf and assume)
    if "numpeaks" in fields and int(fields["numpeaks"]) != len(peak_lines):
        raise ValueError(f"expected {fields['numpeaks']} peak lines, found {len(peak_lines)}")
    peaks = []
    for line in peak_lines:
        pair = line.split(maxsplit=2)
        if len(pair) < 2:
            raise ValueError(f"invalid peak {line!r}")
        mz, intensity = float(pair[0]), float(pair[1])
        if not math.isfinite(mz) or not math.isfinite(intensity) or mz <= 0 or intensity < 0:
            raise ValueError(f"invalid peak {line!r}")
        peaks.append((mz, intensity))
    if not any(intensity > 0 and mz <= precursor + 0.5 for mz, intensity in peaks):
        raise ValueError("no usable fragment peaks")
    identifier = _identifier(fields)
    values = {"Precursor": precursor, "Adduct": adduct, "spectra": peaks}
    if with_smiles:
        smile = fields.get("smile")
        if not smile or Chem.MolFromSmiles(smile) is None:
            raise ValueError("missing or invalid SMILES")
        row = {"smile": smile, **values}
        if identifier:
            row["Unique_ID"] = identifier
        return row
    return {"Unique_ID": identifier or f"feature_{number:04d}", **values}


def read_spectra(path, *, with_smiles, selected_adduct=None, assume_adduct=False):
    """Return MS/MS spectra from MSP or MGF, detecting the format from its contents."""
    if selected_adduct is not None and selected_adduct not in ADDUCTS:
        raise ValueError("selected_adduct must be '+' or '-'")
    rows = []
    with open(path, encoding="utf-8-sig") as source:
        lines = (line.strip() for line in source)
        lines = (line for line in lines if not line.startswith(("#", ";", "!", "/")))
        first = next((line for line in lines if line), "")
        mgf = first.upper() == "BEGIN IONS" or re.match(r"^[^:=]+=", first) is not None
        for number, fields, peaks in _blocks(chain([first], lines), mgf):
            if mgf and fields.get("mslevel", "2") == "1":
                continue
            if fields.get("mslevel", "2") != "2":
                raise _record_error(number, fields, "expected an MS/MS spectrum")
            try:
                rows.append(_spectrum(fields, peaks, mgf, with_smiles, selected_adduct,
                                      assume_adduct, number))
            except ValueError as exc:
                raise _record_error(number, fields, str(exc)) from exc
    if not rows:
        raise SpectrumInputError("No MS/MS spectra found in the input")
    return pd.DataFrame(rows)
