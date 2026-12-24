//! Encode the Y4M byte stream as it is produced by a Cinema replay.

use std::fs::File;
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use flife_core::CoreError;

use super::{Y4M_TO_H264, io as storage};

/// An ffmpeg process consuming one Y4M stream. A successful finish publishes
/// the MP4 after its index is complete. Dropping it aborts the encoder.
#[derive(Debug)]
pub struct StreamingMp4 {
    child: Option<Child>,
    temporary: Option<tempfile::TempPath>,
    destination: PathBuf,
    errors: File,
}

impl StreamingMp4 {
    /// All ffmpeg arguments before the staged output path. Limit the direct
    /// encoder's decoder, filter graph, reference frames and frame queues while
    /// it shares the host with the replay. The file-encode profile is independent.
    pub fn arguments() -> impl Iterator<Item = &'static str> {
        [
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-filter_threads",
            "1",
            "-threads:v",
            "1",
            "-thread_queue_size",
            "1",
            "-probesize",
            "32",
            "-analyzeduration",
            "1",
            "-fpsprobesize",
            "0",
            "-f",
            "yuv4mpegpipe",
            "-i",
            "pipe:0",
        ]
        .into_iter()
        .chain(Y4M_TO_H264)
        .chain([
            "-threads:v",
            "1",
            "-refs",
            "1",
            "-bf",
            "0",
            "-x264-params",
            "rc-lookahead=0:sync-lookahead=0:lookahead-threads=1",
            "-f",
            "mp4",
        ])
    }

    /// Open a new encoder. Its output is staged beside the destination.
    ///
    /// # Errors
    /// Returns a storage error for an unavailable output directory or existing
    /// destination, and a capability error if ffmpeg cannot start.
    pub fn new(destination: &Path) -> Result<Self, CoreError> {
        let failed = |error: io::Error| storage("stage streamed MP4", destination, &error);
        if destination.try_exists().map_err(failed)? {
            return Err(failed(io::ErrorKind::AlreadyExists.into()));
        }
        let parent = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let temporary = tempfile::NamedTempFile::new_in(parent)
            .map_err(failed)?
            .into_temp_path();
        // Use a file so encoder diagnostics cannot fill a pipe and stall a frame write.
        let errors = tempfile::tempfile().map_err(failed)?;
        let child = Command::new("ffmpeg")
            .args(Self::arguments())
            .arg(&*temporary)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::from(errors.try_clone().map_err(failed)?))
            .spawn()
            .map_err(|error| CoreError::MissingCapability {
                capability: format!("ffmpeg, to stream a Cinema MP4: {error}"),
            })?;
        Ok(Self {
            child: Some(child),
            temporary: Some(temporary),
            destination: destination.to_owned(),
            errors,
        })
    }

    fn closed() -> io::Error {
        io::Error::new(io::ErrorKind::BrokenPipe, "the video encoder is closed")
    }

    /// Close the input, wait for ffmpeg and publish the finished file.
    ///
    /// # Errors
    /// A failed encode includes ffmpeg's diagnostic. A competing output
    /// at the destination is preserved.
    pub fn finish(mut self) -> Result<(), CoreError> {
        let failed = |error: io::Error| storage("finish streamed MP4", &self.destination, &error);
        let child = self.child.as_mut().ok_or_else(|| failed(Self::closed()))?;
        drop(child.stdin.take());
        let status = child.wait().map_err(failed)?;
        self.child = None;
        if !status.success() {
            self.errors.rewind().map_err(failed)?;
            let mut message = Vec::new();
            (&mut self.errors)
                .take(8192)
                .read_to_end(&mut message)
                .map_err(failed)?;
            return Err(CoreError::StateConflict {
                operation: "encode video",
                detail: format!(
                    "ffmpeg exited with {status}: {}",
                    String::from_utf8_lossy(&message).trim()
                ),
            });
        }
        let path = self
            .temporary
            .take()
            .ok_or_else(|| failed(Self::closed()))?;
        File::options()
            .write(true)
            .open(&*path)
            .and_then(|file| file.sync_all())
            .map_err(failed)?;
        path.persist_noclobber(&self.destination)
            .map_err(|error| failed(error.error))
    }
}

impl Write for StreamingMp4 {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.child
            .as_mut()
            .and_then(|child| child.stdin.as_mut())
            .ok_or_else(Self::closed)?
            .write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.child
            .as_mut()
            .and_then(|child| child.stdin.as_mut())
            .ok_or_else(Self::closed)?
            .flush()
    }
}

impl Drop for StreamingMp4 {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::expect_used,
        reason = "an unexpected encoder failure fails the test"
    )]

    use super::*;
    use crate::render::video_encoder;

    fn two_frames() -> Vec<u8> {
        let mut source = b"YUV4MPEG2 W16 H16 F30:1 Ip A1:1 C420mpeg2\n".to_vec();
        for luma in [32, 192] {
            source.extend_from_slice(b"FRAME\n");
            source.extend_from_slice(&[luma; 16 * 16]);
            source.extend_from_slice(&[128; 2 * 8 * 8]);
        }
        source
    }

    fn decode(path: &Path) -> Vec<u8> {
        let output = Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-i"])
            .arg(path)
            .args(["-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"])
            .output()
            .expect("decode movie");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    }

    #[test]
    fn streamed_and_file_encoders_decode_to_the_same_frames() {
        if video_encoder().is_err() {
            return;
        }
        let dir = tempfile::tempdir().expect("temporary directory");
        let input = two_frames();
        let raw = dir.path().join("source.y4m");
        let baseline = dir.path().join("baseline.mp4");
        std::fs::write(&raw, &input).expect("reference Y4M");
        // Identical input samples and encoder profile, with a file in place of stdin.
        let args = StreamingMp4::arguments().map(|arg| {
            if arg == "pipe:0" {
                raw.as_os_str()
            } else {
                std::ffi::OsStr::new(arg)
            }
        });
        let encoded = Command::new("ffmpeg")
            .args(args)
            .arg(&baseline)
            .output()
            .expect("reference encode");
        assert!(
            encoded.status.success(),
            "{}",
            String::from_utf8_lossy(&encoded.stderr)
        );
        let target = dir.path().join("streamed.mp4");
        let mut pipe = StreamingMp4::new(&target).expect("open encoder");
        for chunk in input.chunks(73) {
            pipe.write_all(chunk).expect("write chunk");
        }
        assert!(!target.exists());
        pipe.finish().expect("finish encode");
        let pixels = decode(&target);
        assert_eq!(pixels.len(), 2 * 16 * 16 * 3 / 2);
        assert_ne!(&pixels[..384], &pixels[384..]);
        assert_eq!(pixels, decode(&baseline));
    }

    #[test]
    fn failed_or_abandoned_encodes_clean_up_and_preserve_competing_files() {
        if video_encoder().is_err() {
            return;
        }
        let dir = tempfile::tempdir().expect("temporary directory");
        let target = dir.path().join("capture.mp4");
        let mut invalid = StreamingMp4::new(&target).expect("open invalid encoder");
        invalid
            .write_all(b"invalid header\n")
            .expect("write invalid header");
        assert!(invalid.finish().is_err());
        drop(StreamingMp4::new(&target).expect("open abandoned encoder"));
        assert_eq!(
            std::fs::read_dir(dir.path())
                .expect("directory entries")
                .count(),
            0
        );

        let mut competing = StreamingMp4::new(&target).expect("open racing encoder");
        competing.write_all(&two_frames()).expect("write frames");
        std::fs::write(&target, b"original").expect("competing writer");
        assert!(competing.finish().is_err());
        assert!(StreamingMp4::new(&target).is_err());
        assert_eq!(std::fs::read(&target).expect("original file"), b"original");
        assert_eq!(
            std::fs::read_dir(dir.path())
                .expect("directory entries")
                .count(),
            1
        );
    }
}
