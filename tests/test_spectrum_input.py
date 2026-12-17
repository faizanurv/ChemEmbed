from textwrap import dedent

import pytest

from chemembed.spectrum_io import SpectrumInputError, read_spectra


def read(tmp_path, text, *, sign="+", smiles=False, assume=False):
    path = tmp_path / "galaxy_dataset.dat"
    path.write_text(dedent(text).strip() + "\n")
    return read_spectra(path, with_smiles=smiles, selected_adduct=sign, assume_adduct=assume)


@pytest.mark.parametrize("sign", ["+", "-"])
@pytest.mark.parametrize("smiles", [True, False])
def test_msp_and_mgf_preserve_the_same_spectrum(tmp_path, sign, smiles):
    adduct = f"[M{sign}H]{sign}"
    msp = f"""
        NAME: library name
        PRECURSORMZ: 47.049
        PRECURSORTYPE: {adduct}
        FEATURE_ID: query-7
        SMILES: CCO
        Num Peaks: 2
        31.02 40
        45.03 100 "fragment"
        """
    mgf = f"""
        BEGIN IONS
        TITLE=library name
        FEATURE_ID=query-7
        PEPMASS=47.049 1500
        CHARGE=1{sign}
        ADDUCT={adduct}
        SMILES=CCO
        31.02 40
        45.03 100
        END IONS
        """
    first = read(tmp_path, msp, sign=sign, smiles=smiles)
    second = read(tmp_path, mgf, sign=sign, smiles=smiles)
    assert first.equals(second)
    assert first.iloc[0]["Unique_ID"] == "query-7"
    assert first.iloc[0]["spectra"] == [(31.02, 40.0), (45.03, 100.0)]


def test_mgf_charge_alone_requires_an_explicit_assumption(tmp_path):
    mgf = "CHARGE=1-\nBEGIN IONS\nPEPMASS=100\n10 100\nEND IONS"
    with pytest.raises(SpectrumInputError, match="record 1: missing adduct"):
        read(tmp_path, mgf, sign="-")
    row = read(tmp_path, mgf, sign="-", assume=True).iloc[0]
    assert row["Adduct"] == "[M-H]-"
    assert row["Unique_ID"] == "feature_0001"
    with pytest.raises(SpectrumInputError, match="charge 1-"):
        read(tmp_path, mgf, assume=True)


@pytest.mark.parametrize(("sign", "precursor"), [("+", "100.0"), ("-", "100.123456789")])
def test_single_and_batch_readers_agree(tmp_path, sign, precursor):
    from chemembed.chemembed_by_file import parse_mgf, write_msp
    from chemembed.data_processing import msp_to_dataframe_without_smiles

    mgf = tmp_path / "input.mgf"
    mgf.write_text(
        f"BEGIN IONS\nTITLE=sample scan\nSCANS=42\nPEPMASS={precursor} 200\n"
        f"PRECURSOR_MZ={precursor}00\nION=[M{sign}H]{sign}\nADDUCT=M{sign}H\n"
        "10 1\n20 1\nEND IONS\n"
    )
    direct = read_spectra(mgf, with_smiles=False, selected_adduct=sign)
    records, _ = parse_mgf(mgf)
    msp = tmp_path / "converted.msp"
    assert write_msp(records, msp, f"[M{sign}H]{sign}", "pos" if sign == "+" else "neg") == (1, 0, 0)
    assert direct.equals(msp_to_dataframe_without_smiles(msp))
    assert direct["Unique_ID"].tolist() == ["42"]
    assert direct.iloc[0]["Precursor"] == float(precursor)


def test_legacy_smile_records_and_adjacent_msp_records(tmp_path):
    spectrum = "smile: CCO\nPrecursor: 47\nAdduct: [M+H]+\n20 100"
    rows = read(tmp_path, spectrum + "\n" + spectrum, smiles=True)
    assert rows["smile"].tolist() == ["CCO", "CCO"]
    assert "Unique_ID" not in rows


@pytest.mark.parametrize(("fields", "message"), [
    ("Adduct: [M+H]+", "missing precursor"),
    ("Precursor: 100", "missing adduct"),
    ("Precursor: nan\nAdduct: [M+H]+", "finite and positive"),
    ("Precursor: 100\nAdduct: [M-H]-", "conflicts with the selected"),
    ("Precursor: 100\nAdduct: [M+Na]+", "unsupported adduct"),
    ("Precursor: 100\nAdduct: [M+H]+\nIONMODE: negative", "polarity negative"),
    ("Precursor: 100\nAdduct: [M+H]+\nCHARGE: 2+", "charge 2"),
    ("Precursor: 100\nPrecursorMZ: 99\nAdduct: [M+H]+", "conflicting precursor"),
])
def test_bad_second_record_identified_before_scoring(tmp_path, fields, message):
    valid = "Name: first\nPrecursor: 75\nAdduct: [M+H]+\n10 50\n"
    with pytest.raises(SpectrumInputError, match=rf"record 2 \(second\): .*{message}"):
        read(tmp_path, valid + "Name: second\n" + fields + "\n30 100")


@pytest.mark.parametrize(("text", "message"), [
    ("", "No MS/MS spectra"),
    ("BEGIN IONS\nTITLE=torn\nPEPMASS=100", "record 1 .*missing END IONS"),
    ("Name: empty\nPrecursor: 100\nAdduct: [M+H]+", "no usable fragment peaks"),
    ("Name: empty\nPrecursor: 100\nAdduct: [M+H]+\n20 0", "no usable fragment peaks"),
    ("Name: truncated\nPrecursor: 100\nAdduct: [M+H]+\nNum Peaks: 2\n30 10", "expected 2 peak lines"),
    ("Name: broken\nPrecursor: 100\nAdduct: [M+H]+\n20 nan", "invalid peak"),
])
def test_malformed_spectra(tmp_path, text, message):
    with pytest.raises(SpectrumInputError, match=message):
        read(tmp_path, text)


@pytest.mark.parametrize("smile_field", ["", "SMILES: ???\n"])
def test_structure_is_required_in_annotated_mode(tmp_path, smile_field):
    with pytest.raises(SpectrumInputError, match=r"record 1 \(example\): missing or invalid SMILES"):
        read(tmp_path, "Name: example\n" + smile_field + "Precursor: 100\nAdduct: [M+H]+\n10 100", smiles=True)


def test_identifiers_survive_preprocessing(tmp_path):
    from chemembed.data_processing import (
        preprocess_spectra_with_smiles, preprocess_spectra_without_smiles,
        process_data_with_smiles, process_data_without_smiles,
    )
    record = "NAME: Unknown\nSMILES: CCO\nPRECURSORMZ: 47\nPRECURSOR_TYPE: [M+H]+\n31 100\n"
    anonymous = read(tmp_path, record + "\n" + record)
    data = process_data_without_smiles(preprocess_spectra_without_smiles(anonymous, 1), .01, .01, 100)
    assert data["Unique_ID"].tolist() == ["Unknown", "Unknown"]
    second = record.replace("NAME: Unknown", "Name: second")
    annotated = read(tmp_path, record + "\n" + second, smiles=True)
    data = process_data_with_smiles(preprocess_spectra_with_smiles(annotated, 1), .01, .01, 100)
    assert set(data["Unique_ID"]) == {"Unknown", "second"}
