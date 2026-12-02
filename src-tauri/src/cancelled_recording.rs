//! Keeps a cancelled dictation in History instead of dropping it, so speech
//! cut off by an accidental cancel can be copied from there. Nothing is
//! pasted or post-processed: the entry is transcribed by the background job
//! queue, quietly (no notices), and a failure leaves it for the user to retry.

use std::path::Path;
use std::sync::Arc;

use log::{error, info};
use tauri::{AppHandle, Manager};

use crate::audio_toolkit::constants::WHISPER_SAMPLE_RATE;
use crate::managers::history::HistoryManager;
use crate::managers::transcription_jobs::TranscriptionJobManager;

/// Shortest cancelled recording kept (1 s of speech; the samples already
/// passed VAD): a shorter one is a stray keypress, not lost speech.
const MIN_KEPT_SAMPLES: usize = WHISPER_SAMPLE_RATE as usize;

/// File name prefix of a kept recording. The History page uses it to show
/// such an entry without text as "not transcribed" rather than "failed".
pub const FILE_PREFIX: &str = "handy-cancelled-";

/// Whether `samples` are worth keeping.
pub fn worth_keeping(samples: &[f32]) -> bool {
    samples.len() >= MIN_KEPT_SAMPLES
}

/// Writes audio that isn't on disk yet, then adds and queues its entry.
/// Synchronous (a WAV write takes milliseconds), so the job holds the model
/// before the caller decides whether to unload it. Returns whether it is
/// kept; when not, the caller unloads as it would after any cancel.
pub fn keep_samples(app: &AppHandle, samples: Vec<f32>) -> bool {
    if !worth_keeping(&samples) {
        return false;
    }
    let hm = app.state::<Arc<HistoryManager>>();
    let file_name = format!(
        "{}{}.wav",
        FILE_PREFIX,
        chrono::Utc::now().timestamp_millis()
    );
    let path = hm.get_audio_file_path(&file_name);
    // Written aside and renamed, so a crash never leaves a partial one.
    let partial = path.with_extension("wav.partial");
    let saved = crate::audio_toolkit::save_wav_file(&partial, &samples)
        .and_then(|()| std::fs::rename(&partial, &path).map_err(Into::into));
    if let Err(e) = saved {
        error!("Failed to save the cancelled recording: {}", e);
        remove(&partial);
        return false;
    }
    add_and_queue(app, file_name)
}

/// Adds and queues an entry for a dictation's own recording, already saved
/// as `file_name`. Renamed first so History knows it was cancelled.
pub fn keep_wav(app: &AppHandle, file_name: String) {
    let hm = app.state::<Arc<HistoryManager>>();
    let kept_name = format!("{}{}", FILE_PREFIX, file_name);
    let file_name = match std::fs::rename(
        hm.get_audio_file_path(&file_name),
        hm.get_audio_file_path(&kept_name),
    ) {
        Ok(()) => kept_name,
        Err(e) => {
            error!("Failed to rename the cancelled recording: {}", e);
            file_name
        }
    };
    add_and_queue(app, file_name);
}

/// Deletes a cancelled dictation's recording that heard nothing: there is no
/// speech to recover, and a job on it could only fail.
pub fn discard_wav(app: &AppHandle, file_name: &str) {
    remove(
        &app.state::<Arc<HistoryManager>>()
            .get_audio_file_path(file_name),
    );
}

/// Never post-processed: a cancel must not send text to an LLM on its own.
fn add_and_queue(app: &AppHandle, file_name: String) -> bool {
    let hm = app.state::<Arc<HistoryManager>>();
    match hm.save_entry(file_name, String::new(), false, None, None, None) {
        Ok(entry) => {
            info!("Kept the cancelled recording as history entry {}", entry.id);
            app.state::<Arc<TranscriptionJobManager>>()
                .queue_cancelled(entry.id);
            true
        }
        // The WAV stays: save_entry can fail in its retention cleanup after
        // the row is already in, and that row needs its recording to retry.
        Err(e) => {
            error!("Failed to save the cancelled recording to history: {}", e);
            false
        }
    }
}

/// Best-effort cleanup; the caller is already reporting the failure.
fn remove(path: &Path) {
    if let Err(e) = std::fs::remove_file(path) {
        if e.kind() != std::io::ErrorKind::NotFound {
            error!("Failed to remove {}: {}", path.display(), e);
        }
    }
}
