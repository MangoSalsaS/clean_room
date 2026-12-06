# CleanRoom project website

Open `index.html` in a browser. The site is static and works without installing dependencies. To preview it over HTTP, run `python3 -m http.server 8000 --bind 127.0.0.1` from this folder and visit `http://127.0.0.1:8000`.

The benchmark in `data.js` comes from `clean-room-code/final-experiment/comparison.json`. The two replays and action logs come from the bfloat16 PPO recordings in `temp_testing/metal-bfloat16`. The room artwork is cropped from a simulator recording. The report and replay media are bundled so the site can be served independently of the rest of CS230.
