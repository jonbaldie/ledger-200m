#!/bin/sh
set -eu
export LC_ALL=C
tested=0

reconstruct() {
    [ -f "$1" ] || return 0
    echo "Checking $1"
    code=$(./ledger encode "$1" < examples/example.csv)
    printf '%s\n' "$code" | awk -F, 'NF != 64 {exit 1}'
    decoded=$(printf '%s\n' "$code" | ./ledger decode "$1")
    direct=$(./ledger reconstruct "$1" < examples/example.csv)
    [ "$decoded" = "$direct" ]
    printf '%s\n' "$direct" | awk -F, -v assets="$2" '
        NF != 128 || sprintf("%.2f", $1 / 1000) != assets {exit 1}'
    tested=$((tested + 1))
}

predict() {
    [ -f "$1" ] || return 0
    echo "Checking $1"
    row=$(./ledger "$2" "$1" < "examples/$3.csv")
    printf '%s\n' "$row" | awk -F, -v column="$5" '
        NR == 1 {if (NF != 128) exit 1; split($0, values); next}
        FNR > 1 {
            difference = values[FNR-1] * 1000 - $column
            if (difference < -1 || difference > 1) {
                print "Unexpected estimate for", $1, $2
                exit 1
            }
        }
        END {if (FNR != 129) exit 1}' - "examples/$4.csv"
    tested=$((tested + 1))
}

predict forecast.bin forecast history forecast 3
predict forecast3b.bin forecast history forecast3b 4
predict forecast_control.bin forecast history forecast3b 5
predict masked.bin impute partial completion 4
reconstruct model.bin 150.79
reconstruct model3b.bin 151.36
if [ "$tested" -eq 0 ]; then
    echo "Download at least one original checkpoint into the repository root." >&2
    exit 1
fi
echo "Verified $tested checkpoints"
