#!/bin/bash
if [[ "$1" =~ ^[0-9]+$ ]] && [ "$1" -gt "0" ]; then
  NUM_ITER=$1
else
  NUM_ITER=500
fi

echo "Running $NUM_ITER iterations..."

cd Aeneas/aeneas
for ((i = 1; i <= $NUM_ITER; i++))
	do
	python -m aeneas.tools.execute_task ~/assets/audio/p001.mp3 ~/assets/text/p001.xhtml "task_language=eng|os_task_file_format=smil|os_task_file_smil_audio_ref=audio.mp3|os_task_file_smil_page_ref=page.xhtml|is_text_type=unparsed|is_text_unparsed_id_regex=f[0-9]+|is_text_unparsed_id_sort=numeric" map.smil > /dev/null 2>&1
	printf "PROGRESS: %.3f\n" "$((10**3 * $i/$NUM_ITER))e-3"
done
