#!/bin/bash
if [[ "$1" =~ ^[0-9]+$ ]] && [ "$1" -gt "0" ]; then
  iteration_count=$1
else
  iteration_count=20
fi

echo "Running $iteration_count iterations..."

assets_count=$(ls assets | wc -l)
total_img_count=$(( $iteration_count*$assets_count ))
progress_count=0

for ((i = 1; i <= $iteration_count; i++)); do
	for FILE in $(ls assets)
		do  pocketsphinx_continuous -infile ~/assets/$FILE -logfn /dev/null > /dev/null 2>&1
		progress_count=$(( progress_count + 1 ))
		printf "PROGRESS: %.3f\n" "$((10**3 * $progress_count/$total_img_count))e-3"
	done 
done


