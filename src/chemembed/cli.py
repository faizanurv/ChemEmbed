# cli.py

import argparse
from .chemembed_single_file import run
from .spectrum_io import SpectrumInputError
from .reference_utils import DEFAULT_PRECURSOR_TOLERANCE_PPM


def main():
    """
        A cli targeted invocation, where all the configuration settings come from command line arguments.
    """
    parser = argparse.ArgumentParser(description='Process and predict mass spectrometry data.')
    # input type
    parser.add_argument('--input_file_type', type=str, default='with_smiles', choices=["with_smiles", "without_smiles"], help='Whether the spectra include SMILES.')
    parser.add_argument('--adduct', type=str, default='+', choices=["+", "-"], help='Choose "-" for M-H or "+" for M+H based on the adduct type.')

    # input files
    parser.add_argument('--input', help='MS/MS spectra in MSP or MGF format.')
    parser.add_argument('--assume_adduct', action='store_true',
                        help='Use the selected adduct for MGF spectra with no adduct field.')
    parser.add_argument('--msp_file_positive', type=str, help='Path to the positive mode spectra file.')
    parser.add_argument('--msp_file_negative', type=str, help='Path to the negative mode spectra file.')

    # models
    parser.add_argument('--model_path_positive', type=str, help='Path to the trained positive mode model.')
    parser.add_argument('--model_path_negative', type=str, help='Path to the trained negative mode model.')
    parser.add_argument('--reference_database', type=str, required=True, help='Path to your reference database as pkl file.')

    # parameters
    parser.add_argument('--intensity_threshold', type=float, default =1, help='Intensity threshold in percentage.')
    parser.add_argument('--tolerance', type=float, default =0.01, help='Tolerance.')
    parser.add_argument('--resolution', type=float, default =0.01, help='Resolution.')
    parser.add_argument('--max_mz', type=float, default =700, help='Max MZ.')
    parser.add_argument('--top_n_candidates', type=int, default =5, help='Top N candidates.')
    parser.add_argument('--precursor_tolerance_ppm', type=float,
                        default=DEFAULT_PRECURSOR_TOLERANCE_PPM,
                        help='Precursor mass tolerance in ppm for candidate retrieval '
                             '(5 is typical for Orbitrap, 10-20 for QTOF). '
                             '0 selects the legacy exact 3-decimal bucket, which misses '
                             'about half of all correct candidates; use it only to '
                             'reproduce pre-1.2.0 results.')

    # outputs
    parser.add_argument('--preprocessed_data', type=str, default='preprocessed_data.pkl', help='Path to save preprocessed data as pkl file.')
    parser.add_argument('--prediction_results', type=str, default='prediction_results.csv', help='Path to save prediction results as csv file.')

    args = parser.parse_args()

    polarity_file = 'msp_file_positive' if args.adduct == '+' else 'msp_file_negative'
    if args.input and getattr(args, polarity_file):
        parser.error(f"choose either --input or --{polarity_file}")
    if not args.input and not getattr(args, polarity_file):
        parser.error(f"--input or --{polarity_file} is required for this polarity")

    if args.adduct == "+" and not args.model_path_positive:
        parser.error("--model_path_positive is required when --adduct is '+'")

    if args.adduct == "-" and not args.model_path_negative:
        parser.error("--model_path_negative is required when --adduct is '-'")


    try:
        run(vars(args))
    except SpectrumInputError as exc:
        parser.exit(2, f"Input error: {exc}\n")


if __name__ == "__main__":
    main()
