#!/usr/bin/env bash
# Run from the repository root. Set OUT, WORKERS or PYTHON to override defaults.
set -euo pipefail

py=${PYTHON:-python}
out=${OUT:-result/revision}
workers=${WORKERS:-2}
protein=revision/protein
cells=revision/single_cell
fractions=$cells/label_fractions
p=$out/protein
c=$out/single_cell
source_p=${PROTEIN_SOURCE:-$p/source}
source_c=${CELL_SOURCE:-$c/source}

case "${1:-help}" in
    graphs)
        "$py" "$protein/build_inputs.py" --stage graphs --output "$p/source"
        ;;
    prepare-protein)
        if [[ -z "${PROTEIN_SOURCE:-}" ]]; then
            "$py" "$protein/build_inputs.py" --stage full --output "$source_p" --workers "$workers"
        fi
        args=(--source "$source_p" --output "$p/inputs" --workers "$workers")
        if [[ -n "${SPECTRA:-}" ]]; then args+=(--spectra "$SPECTRA"); fi
        "$py" "$protein/cross_protein/prepare.py" "${args[@]}"
        "$py" "$protein/within_protein/prepare.py" --source "$source_p" --output "$p/data"
        ;;
    within|short)
        script=run
        if [[ "$1" == short ]]; then script=short_proteins; fi
        "$py" "$protein/within_protein/$script.py" --data "$p/data" \
            --spectrum "$p/inputs/fresh.npz" --output "$p/within" --workers "$workers"
        ;;
    cross)
        "$py" "$protein/cross_protein/controls.py" --source "$source_p" --inputs "$p/inputs"
        "$py" "$protein/cross_protein/lopo.py" --inputs "$p/inputs" \
            --output "$p/cross" --analysis all --workers "$workers"
        ;;
    window)
        "$py" "$protein/observation_window/run.py" --source "$source_p" \
            --output "$p/window" --workers "$workers"
        ;;
    single-level)
        "$py" "$protein/within_protein/single_level.py" --source "$source_p" --data "$p/data" \
            --spectrum "$p/inputs/fresh.npz" --output "$p/single_level" --workers "$workers"
        ;;
    prepare-cell)
        if [[ -z "${CELL_SOURCE:-}" ]]; then
            "$py" "$cells/build_inputs.py" --counts "${COUNTS:?Set COUNTS to the expression and label directory}" \
                --output "$source_c" --workers "$workers"
        fi
        "$py" "$cells/controls/prepare.py" --pcode . --archives "$source_c" --output "$c/controls_input"
        "$py" "$fractions/prepare_inputs.py" --pcode . --archives "$source_c" --output "$c/inputs"
        ;;
    cell-controls)
        "$py" "$cells/controls/run.py" --data-root "$c/controls_input" --output "$c/controls"
        ;;
    fractions|limited)
        mode=unit
        if [[ "$1" == fractions ]]; then
            : "${COUNTS:?Set COUNTS to the expression and label directory}"
            mode=fixed
        fi
        mkdir -p "$c/$mode"
        lib="$c/$mode/rk4.so"
        nvcc -O3 -arch="${CUDA_ARCH:-sm_86}" -shared -Xcompiler -fPIC "$fractions/rk4.cu" -lcublas -o "$lib"
        "$py" "$fractions/simulate.py" --inputs "$c/inputs" --library "$lib" \
            --mode "$mode" --graphs "$c/controls_input/graphs" --output "$c/$mode/features"
        args=(--inputs "$c/inputs" --features "$c/$mode/features" --workers "$workers" --output "$c/$mode")
        if [[ "$mode" == fixed ]]; then
            "$py" "$fractions/prepare_pca.py" --counts "$COUNTS" --inputs "$c/inputs" --output "$c/pca"
            "$py" "$fractions/fixed.py" "${args[@]}" --pca "$c/pca"
        else
            "$py" "$fractions/control.py" "${args[@]}"
        fi
        ;;
    coupling)
        "$py" "$cells/controls/coupling.py" --archives "${ML4:?Set ML4 to the archived score directory}" \
            --output "$c/coupling"
        ;;
    *)
        echo 'Usage: bash revision/run.sh <task>'
        echo 'Protein: graphs, prepare-protein, within, short, cross, window, single-level'
        echo 'Cells:   prepare-cell, cell-controls, fractions, limited, coupling'
        echo 'Reuse inputs: PROTEIN_SOURCE (graph/feature archive), SPECTRA (fresh.npz), CELL_SOURCE (preprocessed + topo_features).'
        echo 'External inputs: COUNTS (expression and labels), ML4 (classifier grids for coupling).'
        [[ "${1:-help}" == help || "$1" == --help ]]
        ;;
esac
