# GestureGroove

GestureGroove is a webcam-driven Spotify controller with a user-trained gesture classifier. The browser detects hands with MediaPipe Tasks Vision and draws the 21 landmarks locally. It sends normalized landmark coordinates to a local FastAPI service for inference. The same service stores samples and trains Random Forest, SVM, or MLP models.

## Features

- Live webcam and MediaPipe Hand Landmarker overlay, including up to two tracked hands.
- Capture custom samples for `OPEN_PALM`, `THUMBS_UP`, `TWO_FINGERS`, `SWIPE_LEFT`, `SWIPE_RIGHT`, and `PINCH`.
- JSONL dataset persistence, per-label counts, CSV export, and dataset deletion.
- Random Forest (default), SVM, and MLP training with held-out accuracy, classification report, and confusion matrix.
- Session grouped train/test split when multiple capture sessions are available; stratified fallback for a single session.
- Model persistence and confidence-based prediction.
- Spotify Authorization Code with PKCE in the browser. Tokens are kept in session storage and refreshed when possible; no client secret is used.
- Now playing, play/pause, next, previous, and save current track.
- Confidence and cooldown controls; gesture stability gating avoids repeated commands.

## Architecture

`frontend/` is React + TypeScript + Vite + Tailwind. MediaPipe runs in the browser; only landmark values and a brief motion trace are sent to the API. `backend/app/main.py` implements dataset, prediction, training, metrics, and an optional Spotify control proxy. The UI currently calls the Spotify Web API directly with the PKCE access token.

## Requirements

- Node.js 22 or later and npm.
- Python 3.10 or later.
- A modern browser with webcam support. Webcam access needs localhost or HTTPS.
- A Spotify Developer app and Spotify Premium playback account. Spotify playback commands need an active Spotify Connect device.

## Local setup

1. Configure Spotify. In the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard), create an app and add this Redirect URI exactly: `http://127.0.0.1:5173`. Add the app owner under User Management if the app is in Development Mode. Copy the Client ID only.
2. Copy `frontend/.env.example` to `frontend/.env.local`, then set `VITE_SPOTIFY_CLIENT_ID`. Keep `VITE_SPOTIFY_REDIRECT_URI=http://127.0.0.1:5173` and `VITE_API_URL=http://localhost:8000`. Do not put a Spotify Client Secret in the frontend.
3. Start the backend:

   ```powershell
   cd backend
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

4. In another terminal, start the frontend:

   ```powershell
   cd frontend
   npm install
   npm run dev
   ```

5. Open `http://127.0.0.1:5173`, connect Spotify, start a track on Spotify (or another Connect device), and allow camera access.

The API docs are at `http://localhost:8000/docs`.

## Collecting and training

Open **Dataset lab**, start the camera, choose a label, and capture samples while varying hand angle, distance, and position. Aim for 20–30 or more samples for every gesture you want to use. Capture multiple sessions: samples from one session are kept together for the evaluation split. Swipe labels record a short recent wrist-x motion trace along with the hand landmarks. For reliable motion classes, make the swipe during each labeled capture and gather examples moving in both directions for the respective labels.

Open **Model training**, select a classifier, and press **Train model**. The service requires at least 30 samples, two labels, and five samples per included label. The model and metrics are saved under `backend/trained_models/`; the dataset lives in `backend/dataset/`. These generated files are ignored by Git. Export from Dataset lab before clearing or moving the dataset.

## Gesture controls

| Gesture | Action |
| --- | --- |
| Open palm | Play or pause |
| Thumbs up | Save current track to library |
| Two fingers | Next track |
| Swipe left | Previous track |
| Swipe right | Next track |
| Pinch | Unavailable: Spotify has no Web API mute action |

Spotify's Web API control commands target an active Spotify device. They do not play audio in the browser. The signed-in user needs Premium for playback-control commands; Spotify may also reject commands due to scopes, device state, account eligibility, or API policy. GestureGroove displays those failures rather than reporting success. The app requests `user-read-playback-state`, `user-read-currently-playing`, `user-modify-playback-state`, and `user-library-modify`.

## API

- `GET /health` — API and model status.
- `POST /predict` — `{ "landmarks": [{"x":0,"y":0,"z":0}, ... 21], "sequence": [], "confidence_threshold": 0.78, "metadata": {} }`.
- `POST /dataset` — store one labeled sample (label, landmarks, sequence, session_id).
- `GET /dataset` — sample rows and counts.
- `DELETE /dataset` — clear all samples; `DELETE /dataset/{sample_id}` removes one.
- `GET /dataset/export` — CSV download.
- `POST /model/train` — `{ "classifier": "random_forest" }` (or `svm`, `mlp`).
- `GET /model/status` and `GET /model/metrics` — model state and metrics.
- `POST /control` — optional Spotify proxy with `{ "access_token": "...", "action": "next" }`. The service does not persist this token.

## Deployment

`render.yaml` defines a free Render static frontend and FastAPI service. The static frontend is configured to use `https://gesturegroove-web.onrender.com` as the Spotify redirect URI. If Render assigns a different frontend hostname, update `VITE_SPOTIFY_REDIRECT_URI` and register that exact URL in the Spotify Developer Dashboard before connecting an account. Render prompts for the Spotify Client ID when creating the Blueprint.

To deploy, create a Blueprint in Render from this GitHub repository and select `render.yaml`. After both services deploy, add the deployed frontend URL as a Spotify Redirect URI. Render builds the frontend with the API hostname and allows that hostname through backend CORS. The frontend must use HTTPS for camera access. Render's free backend has an ephemeral filesystem: its dataset and trained model can be lost when the service sleeps, restarts, or redeploys, and an idle service can take about a minute to wake. Export your dataset CSV regularly. For persistent model and dataset storage, upgrade the backend and add a persistent disk.

The dataset and training endpoints currently do not require application login. Before using this as a shared public service, add user authentication and rate limits; CORS does not prevent non-browser clients from calling the API. For a single-machine development environment, `docker compose up --build` starts both services; configure the Spotify Client ID through a local frontend env file as above.

### Railway alternative

The root `Dockerfile` builds the React frontend and FastAPI backend into one service. Set `VITE_SPOTIFY_CLIENT_ID` as a Railway build variable, mount one Railway volume at `/data`, and set `GESTUREGROOVE_DATA_DIR=/data`. Add the resulting Railway public URL as the Spotify Redirect URI; if `VITE_SPOTIFY_REDIRECT_URI` is unset, the app uses its own public origin. Railway's free plan currently includes a 0.5 GB volume and $5/month of usage credit; the service sleeps while idle and wakes on request. Review account usage limits before deployment.

## Troubleshooting

- **Camera denied:** allow camera permission for localhost/HTTPS, then reload or restart the camera.
- **No hand found:** improve lighting, keep the full hand in frame, and avoid hand overlap.
- **No trained model:** collect labeled samples and train. There are no hardcoded predictions.
- **Insufficient dataset:** add at least 30 samples, at least two labels, and five samples per class; 20+ per label is recommended.
- **Spotify 401:** reconnect to renew authorization.
- **Spotify 403 / no device:** verify Premium, requested scopes, and that a Spotify Connect device is open and active.
- **Pinch says unsupported:** Spotify does not expose a mute command; map it to a supported control in a future customization layer.

## Limitations

The current live capture UI submits a single labeled sample at a time; for swipe labels it includes a short recent wrist-x trace. Dynamic recognition quality depends on collecting representative sequences. The backend motion feature is intentionally compact and does not yet implement a learned sequence architecture. Multi-hand detection is drawn, while classification currently uses the first detected hand.
