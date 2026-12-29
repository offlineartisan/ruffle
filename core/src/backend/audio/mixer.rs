use super::decoders::{
    self, AdpcmDecoder, Decoder, G711ALawDecoder, G711MuLawDecoder, PcmDecoder, SeekableDecoder,
};
use super::{SoundHandle, SoundInstanceHandle, SoundStreamInfo, SoundTransform};
use crate::backend::audio::{DecodeError, RegisterError};
use crate::tag_utils::SwfSlice;
use ruffle_common::buffer::Substream;
use ruffle_common::duration::FloatDuration;
use slotmap::SlotMap;
use std::io::Cursor;
use std::sync::{Arc, Mutex, RwLock};
use swf::AudioCompression;

/// Holds the last 2048 output audio frames. Frames can be written to it one by
/// one, and the last completely filled 1024-wide window can be read from it.
struct CircBuf {
    pub samples: [[f32; 2]; 2048],
    pub pos: usize,
}

impl CircBuf {
    /// Creates an empty circular buffer.
    pub fn new() -> Self {
        Self {
            samples: [[0.0; 2]; 2048],
            pos: 0,
        }
    }

    /// Writes contiguous planar stereo blocks that do not wrap past the end of the ring.
    #[inline]
    pub fn push_planar<T>(&mut self, left: &[T], right: &[T])
    where
        T: dasp::Sample + dasp::sample::ToSample<f32>,
    {
        let len = left.len();
        debug_assert_eq!(len, right.len());
        debug_assert!(self.pos + len <= 2048);
        let dst = &mut self.samples[self.pos..self.pos + len];
        for ((out, &l), &r) in dst.iter_mut().zip(left).zip(right) {
            *out = [l.to_sample(), r.to_sample()];
        }
        self.pos = (self.pos + len) & 2047;
    }

    /// Writes `count` silent frames into the ring buffer.
    #[inline]
    pub fn push_silence(&mut self, count: usize) {
        if count >= 2048 {
            self.samples.fill([0.0, 0.0]);
            self.pos = (self.pos + count) & 2047;
            return;
        }
        let first = count.min(2048 - self.pos);
        self.samples[self.pos..self.pos + first].fill([0.0, 0.0]);
        let rest = count - first;
        if rest > 0 {
            self.samples[..rest].fill([0.0, 0.0]);
        }
        self.pos = (self.pos + count) & 2047;
    }

    /// Returns one half of the inner buffer, the one that is not currently
    /// being written to.
    pub fn get(&self) -> &[[f32; 2]; 1024] {
        if self.pos < 1024 {
            self.samples[1024..2048]
                .try_into()
                .expect("Length is 1024, cast is infallible")
        } else {
            self.samples[0..1024]
                .try_into()
                .expect("Length is 1024, cast is infallible")
        }
    }
}

/// An audio mixer for a Flash movie.
///
/// `AudioMixer` manages the audio state for a Flash movie. This can be used by any backend that
/// can output a raw audio stream.
///
/// An `AudioBackend` can forward audio events to the `AudioMixer`, and it will track the state of
// all sounds and mix the audio into an output buffer audio stream.
pub struct AudioMixer {
    /// The currently registered sounds.
    sounds: SlotMap<SoundHandle, Sound>,

    /// The list of actively playing sound instances.
    sound_instances: Arc<Mutex<SlotMap<SoundInstanceHandle, SoundInstance>>>,

    /// The master volume of the audio from [0.0, 1.0].
    volume: Arc<RwLock<f32>>,

    /// The number of channels in the output stream. Must be 1 or 2.
    num_output_channels: u8,

    /// The sample rate of the output stream in Hz.
    output_sample_rate: u32,

    /// The last two windows of output samples.
    output_memory: Arc<RwLock<CircBuf>>,
}

/// An audio stream.
trait Stream: dasp::signal::Signal<Frame = [i16; 2]> + Send + Sync {
    /// The position of this stream in sample frames.
    ///
    /// For infinite streams, this will be the number of sample frames since the start of the
    /// stream, starting from 0.
    /// For finite streams, this will be the sample position in the underlying audio data. This may
    /// not start from 0 if this sound did not start playing from the beginning.
    fn source_position(&self) -> u32;

    /// The sample rate of the underlying audio source of this stream. For example, this will return
    /// 22050 when playing a 22KHz audio file, even if the output rate is 44KHz.
    fn source_sample_rate(&self) -> u16;

    /// Fills up to `buf.len()` stereo frames from this stream, stopping once
    /// `is_exhausted()` is `true` before a frame is pulled. Returns the number
    /// of frames written.
    fn fill_frames(&mut self, buf: &mut [[i16; 2]]) -> usize {
        let mut written = 0;
        for dst in buf.iter_mut() {
            if self.is_exhausted() {
                break;
            }
            *dst = self.next();
            written += 1;
        }
        written
    }
}

/// A stream that wraps a `Decoder`.
struct DecoderStream<D> {
    decoder: D,
    position: u32,
    is_exhausted: bool,
}

impl<D> DecoderStream<D> {
    /// Creates a `DecoderStream` using the given decoder as a source.
    fn new(decoder: D) -> Self {
        Self {
            decoder,
            position: 0,
            is_exhausted: false,
        }
    }
}

impl<D: Decoder> Stream for DecoderStream<D> {
    #[inline]
    fn source_position(&self) -> u32 {
        self.position
    }

    #[inline]
    fn source_sample_rate(&self) -> u16 {
        self.decoder.sample_rate()
    }

    fn fill_frames(&mut self, buf: &mut [[i16; 2]]) -> usize {
        if self.is_exhausted || buf.is_empty() {
            return 0;
        }
        let n = self.decoder.fill_frames(buf);
        self.position += n as u32;
        if n < buf.len() {
            // Preserve per-frame `next()` semantics: the frame that observes EOF
            // marks the stream exhausted and yields `[0, 0]`.
            self.is_exhausted = true;
            buf[n] = [0, 0];
            n + 1
        } else {
            n
        }
    }
}

impl<D: Decoder> dasp::signal::Signal for DecoderStream<D> {
    type Frame = [i16; 2];

    #[inline]
    fn next(&mut self) -> [i16; 2] {
        if let Some(frame) = self.decoder.next() {
            self.position += 1;
            frame
        } else {
            self.is_exhausted = true;
            Default::default()
        }
    }

    #[inline]
    fn is_exhausted(&self) -> bool {
        self.is_exhausted
    }
}

/// Contains the data and metadata for a sound in an SWF file.
///
/// A sound is defined by the `DefineSound` SWF tags and contains the audio data for the sound.
struct Sound {
    /// The format of the sound, including sample rate and compression format.
    format: swf::SoundFormat,

    /// The audio data of this sound.
    ///
    /// This will be compressed in the format indicated by `format.compression`.
    data: Arc<[u8]>,

    /// Number of samples in this audio.
    /// This does not include `skip_sample_frames`.
    num_sample_frames: u32,

    /// The number of sample frames to skip to reach the start of the audio.
    ///
    /// MP3 encoders introduce some silence at the beginning of the audio due to encoder delay.
    /// `skip_sample_frames` indicates how many sample frames to skip to bypass the delay.
    /// This is `0` unless `format.compression` is `AudioCompression::Mp3`.
    skip_sample_frames: u16,
}

/// An actively playing instance of a sound.
/// This sound can be either an event sound (`StartSound`) or
/// a stream sound (`SoundStreamBlock`).
/// The audio thread will iterate through all `SoundInstance`s
/// to fill the audio buffer.
struct SoundInstance {
    /// The handle the sound definition inside `sounds`.
    /// `None` if this is a stream sound.
    #[expect(dead_code)]
    handle: Option<SoundHandle>,

    /// The audio stream. Call `next()` to yield sample frames.
    stream: Box<dyn Stream>,

    /// Flag indicating whether this sound is still playing.
    /// If this flag is false, the sound will be cleaned up during the
    /// next loop of the sound thread.
    active: bool,

    /// The transform for the left channel of this sound instance.
    left_transform: [f32; 2],

    /// The transform for the right channel of this sound instance.
    right_transform: [f32; 2],

    /// Stores the per-channel "peak amplitude" (volume) of this sound
    /// over the last completely mixed 1024-frame long window.
    /// Updated whenever a new buffer is filled completely.
    peak: [f32; 2],

    /// Accumulates the per-channel minimum and maximum sample values
    /// (respectively) of this sound over the buffer currently being
    /// mixed. Used to compute `peak`, and is reset after every time.
    range: ([f32; 2], [f32; 2]),
}

impl SoundInstance {
    /// Creates a new `SoundInstance` from a `Stream`, with a SoundHandle.
    fn new_sound(handle: SoundHandle, stream: Box<dyn Stream>) -> Self {
        SoundInstance {
            handle: Some(handle),
            stream,
            active: true,
            left_transform: [1.0, 0.0],
            right_transform: [0.0, 1.0],
            peak: [0.0, 0.0],
            range: ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]),
        }
    }

    /// Creates a new `SoundInstance` from a `Stream`, for stream sounds.
    ///
    /// Substream-backed sounds also use this.
    fn new_stream(stream: Box<dyn Stream>) -> Self {
        SoundInstance {
            handle: None,
            stream,
            active: true,
            left_transform: [1.0, 0.0],
            right_transform: [0.0, 1.0],
            peak: [0.0, 0.0],
            range: ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]),
        }
    }

    /// Updates `peak` from `range`, and resets the latter to default.
    fn update_peak(&mut self) {
        self.peak[0] = (self.range.1[0] - self.range.0[0]) / 2.0;
        self.peak[1] = (self.range.1[1] - self.range.0[1]) / 2.0;

        self.range = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    }
}

impl AudioMixer {
    /// Creates a new `AudioMixer` with the given number of channels and sample rate.
    pub fn new(num_output_channels: u8, output_sample_rate: u32) -> Self {
        Self {
            sounds: SlotMap::with_key(),
            sound_instances: Arc::new(Mutex::new(SlotMap::with_key())),
            volume: Arc::new(RwLock::new(1.0)),
            num_output_channels,
            output_sample_rate,
            output_memory: Arc::new(RwLock::new(CircBuf::new())),
        }
    }

    /// Creates a proxy that may be sent to a different thread.
    pub fn proxy(&self) -> AudioMixerProxy {
        AudioMixerProxy {
            sound_instances: Arc::clone(&self.sound_instances),
            volume: Arc::clone(&self.volume),
            num_output_channels: self.num_output_channels,
            output_memory: Arc::clone(&self.output_memory),
        }
    }

    /// Mixes audio into the given `output_buffer`.
    ///
    /// All playing sound instances will be sampled and mixed to fill `output_buffer`.
    /// `output_buffer` is expected to be in 2-channel interleaved format.
    pub fn mix<'a, T>(&mut self, output_buffer: &mut [T])
    where
        T: 'a
            + Default
            + dasp::Sample<Signed = T>
            + dasp::sample::ToSample<f32>
            + dasp::sample::FromSample<i16>,
    {
        let mut sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        let volume = *self.volume.read().expect("Cannot be called reentrant");
        let mut output_memory = self
            .output_memory
            .write()
            .expect("Cannot be called reentrant");
        Self::mix_audio::<T>(
            &mut sound_instances,
            volume,
            self.num_output_channels,
            output_buffer,
            &mut output_memory,
        );
    }

    /// Instantiate a seekable decoder for audio data with the given format.
    ///
    /// A seekable decoder is used for:
    ///  * "Event" sounds on the timeline with custom start/loop settings
    ///  * ActionScript sounds that may have a custom start and loop setting
    fn make_seekable_decoder(
        format: &swf::SoundFormat,
        data: Cursor<ArcAsRef>,
    ) -> Result<Box<dyn SeekableDecoder>, decoders::Error> {
        let decoder: Box<dyn SeekableDecoder> = match format.compression {
            AudioCompression::UncompressedUnknownEndian => {
                // Cross fingers that it's little endian.
                tracing::warn!("make_decoder: PCM sound is unknown endian; assuming little endian");
                Box::new(PcmDecoder::new(
                    data,
                    format.is_stereo,
                    format.sample_rate,
                    format.is_16_bit,
                ))
            }
            AudioCompression::Uncompressed => Box::new(PcmDecoder::new(
                data,
                format.is_stereo,
                format.sample_rate,
                format.is_16_bit,
            )),
            AudioCompression::Adpcm => Box::new(AdpcmDecoder::new(
                data,
                format.is_stereo,
                format.sample_rate,
            )?),
            #[cfg(feature = "mp3")]
            AudioCompression::Mp3 => Box::new(decoders::Mp3Decoder::new_seekable(data)?),
            #[cfg(feature = "nellymoser")]
            AudioCompression::Nellymoser => Box::new(decoders::NellymoserDecoder::new(
                data,
                format.sample_rate.into(),
            )),
            AudioCompression::G711ALawPCM => Box::new(G711ALawDecoder::new(data)),
            AudioCompression::G711MuLawPCM => Box::new(G711MuLawDecoder::new(data)),
            _ => return Err(decoders::Error::UnhandledCompression(format.compression)),
        };
        Ok(decoder)
    }

    /// Transforms a `Stream` into a new `Stream` that matches the output sample rate.
    fn make_resampler<S: Stream>(&self, stream: S) -> ResamplerStream<S> {
        ResamplerStream::new(stream, self.output_sample_rate)
    }

    /// Creates a `Stream` for an "event" that decodes and resamples the audio stream to the
    /// output format.
    ///
    /// This also applies the custom envelope, start/end, and looping parameters from `settings`.
    fn make_stream_from_event_sound(
        &self,
        sound: &Sound,
        settings: &swf::SoundInfo,
        data: Cursor<ArcAsRef>,
    ) -> Result<Box<dyn Stream>, DecodeError> {
        // Instantiate a decoder for the compression that the sound data uses.
        let decoder = Self::make_seekable_decoder(&sound.format, data)?;

        // Wrap the decoder into an event sound stream (controls looping/envelope)
        let stream = EventSoundStream::new_with_settings(
            decoder,
            settings,
            sound.num_sample_frames,
            sound.skip_sample_frames,
        );
        // Resample the stream to the output sample rate.
        let stream = self.make_resampler(stream);
        if let Some(envelope) = &settings.envelope {
            let envelope_signal = EnvelopeSignal::new(&envelope[..], self.output_sample_rate);
            Ok(Box::new(MulAmpStream::new(stream, envelope_signal)) as Box<dyn Stream>)
        } else {
            Ok(Box::new(stream) as Box<dyn Stream>)
        }
    }

    /// Creates a `Stream` for a simple "event" sound that decodes and resamples the audio stream
    /// to the output format.
    ///
    /// This is used for cases where there is no custom envelope or looping on the sound instance.
    /// Otherwise, `AudioMixer::make_stream_from_event_sound` should be used.
    fn make_stream_from_simple_event_sound<R: 'static + std::io::Read + Send + Sync>(
        &self,
        format: &swf::SoundFormat,
        data_stream: R,
    ) -> Result<Box<dyn Stream>, DecodeError> {
        // Instantiate a decoder for the compression that the sound data uses.
        let decoder = decoders::make_decoder(format, data_stream)?;

        // Convert the `Decoder` to a `Stream`, and resample it to output sample rate.
        let stream = DecoderStream::new(decoder);
        let stream = self.make_resampler(stream);
        Ok(Box::new(stream))
    }

    /// Creates a `Stream` that decodes and resamples a timeline "stream" sound.
    fn make_stream_from_swf_slice(
        &self,
        stream_info: &swf::SoundStreamHead,
        data_stream: SwfSlice,
    ) -> Result<Box<dyn Stream>, DecodeError> {
        // Instantiate a decoder for the compression that the sound data uses.
        let clip_stream_decoder = decoders::make_stream_decoder(stream_info, data_stream)?;

        // Convert the `Decoder` to a `Stream`, and resample it to the output sample rate.
        let stream = DecoderStream::new(clip_stream_decoder);
        let stream = Box::new(self.make_resampler(stream));
        Ok(stream)
    }

    fn make_stream_from_buffer_substream(
        &self,
        stream_info: &SoundStreamInfo,
        data_stream: Substream,
    ) -> Result<Box<dyn Stream>, DecodeError> {
        // Instantiate a decoder for the compression that the sound data uses.
        let clip_stream_decoder = decoders::make_substream_decoder(stream_info, data_stream)?;

        // Convert the `Decoder` to a `Stream`, and resample it to the output sample rate.
        let stream = DecoderStream::new(clip_stream_decoder);
        let stream = Box::new(self.make_resampler(stream));
        Ok(stream)
    }

    /// Callback to the audio thread.
    /// Refill the output buffer by stepping through all active sounds
    /// and mixing in their output.
    fn mix_audio<'a, T>(
        sound_instances: &mut SlotMap<SoundInstanceHandle, SoundInstance>,
        volume: f32,
        num_channels: u8,
        output_buffer: &mut [T],
        output_memory: &mut CircBuf,
    ) where
        T: 'a
            + Default
            + dasp::Sample<Signed = T>
            + dasp::sample::ToSample<f32>
            + dasp::sample::FromSample<i16>,
    {
        use dasp::{Sample, frame::Frame};

        const MIX_BLOCK_FRAMES: usize = 256;

        let num_channels = usize::from(num_channels);
        assert!(num_channels > 0, "num_channels must be non-zero");

        let total_frames = output_buffer.len() / num_channels;
        if total_frames == 0 {
            sound_instances.retain(|_, sound| sound.active);
            return;
        }

        if sound_instances.is_empty() {
            if num_channels <= 2 {
                output_buffer[..total_frames * num_channels].fill(T::EQUILIBRIUM);
            } else {
                for buf_frame in output_buffer.chunks_exact_mut(num_channels) {
                    buf_frame[0] = T::EQUILIBRIUM;
                    buf_frame[1] = T::EQUILIBRIUM;
                }
            }
            output_memory.push_silence(total_frames);
            return;
        }

        // Adapt the volume for logarithmic hearing.
        let volume_f32 = (10_f32.powf(81_f32.log10() * volume) - 1.0) / 80.0;
        let volume: T::Float = volume_f32.to_sample();

        // Check whether multiplying an `i16` sample by `g` via `(s as f32) * g`
        // stays strictly in normal `f32` range so `((s / 32768) * g) * 32768`
        // cancels the exact power-of-two scale without rounding or subnormal drift.
        #[inline]
        fn is_normal_gain(g: f32) -> bool {
            let a = g.abs();
            a == 0.0 || (1e-30..=1e30).contains(&a)
        }

        let mut src_frames = [[0i16; 2]; MIX_BLOCK_FRAMES];
        let mut src_l = [0i16; MIX_BLOCK_FRAMES];
        let mut src_r = [0i16; MIX_BLOCK_FRAMES];
        let mut tr_l = [0i16; MIX_BLOCK_FRAMES];
        let mut tr_r = [0i16; MIX_BLOCK_FRAMES];
        let mut acc_l = [T::EQUILIBRIUM; MIX_BLOCK_FRAMES];
        let mut acc_r = [T::EQUILIBRIUM; MIX_BLOCK_FRAMES];

        let mut frames_done = 0;
        while frames_done < total_frames {
            // Never cross a 1024-frame peak window boundary mid-block so
            // `update_peak()` fires at the exact same sample positions as the
            // per-frame loop and `output_memory` writes stay contiguous.
            let until_peak = 1024 - (output_memory.pos & 1023);
            let chunk = (total_frames - frames_done)
                .min(MIX_BLOCK_FRAMES)
                .min(until_peak);

            acc_l[..chunk].fill(T::EQUILIBRIUM);
            acc_r[..chunk].fill(T::EQUILIBRIUM);

            for (_, sound) in sound_instances.iter_mut() {
                if !sound.active {
                    continue;
                }
                if sound.stream.is_exhausted() {
                    sound.active = false;
                    continue;
                }

                let n = sound.stream.fill_frames(&mut src_frames[..chunk]);
                if n < chunk {
                    sound.active = false;
                }
                if n == 0 {
                    continue;
                }

                let lt = sound.left_transform;
                let rt = sound.right_transform;

                // Apply per-voice stereo transform into planar `tr_l[..n]`, `tr_r[..n]`.
                if lt == [1.0, 0.0] && rt == [0.0, 1.0] {
                    for i in 0..n {
                        tr_l[i] = src_frames[i][0];
                        tr_r[i] = src_frames[i][1];
                    }
                } else if lt[1] == 0.0 && rt[0] == 0.0 {
                    let (l0, r1) = (lt[0], rt[1]);
                    if is_normal_gain(l0) && is_normal_gain(r1) {
                        for i in 0..n {
                            src_l[i] = src_frames[i][0];
                            src_r[i] = src_frames[i][1];
                        }
                        for (dst, &s) in tr_l[..n].iter_mut().zip(&src_l[..n]) {
                            *dst = (f32::from(s) * l0) as i16;
                        }
                        for (dst, &s) in tr_r[..n].iter_mut().zip(&src_r[..n]) {
                            *dst = (f32::from(s) * r1) as i16;
                        }
                    } else {
                        for i in 0..n {
                            tr_l[i] = Sample::mul_amp(src_frames[i][0], l0);
                            tr_r[i] = Sample::mul_amp(src_frames[i][1], r1);
                        }
                    }
                } else if is_normal_gain(lt[0])
                    && is_normal_gain(lt[1])
                    && is_normal_gain(rt[0])
                    && is_normal_gain(rt[1])
                {
                    let (l0, l1) = (lt[0], lt[1]);
                    let (r0, r1) = (rt[0], rt[1]);
                    for i in 0..n {
                        src_l[i] = src_frames[i][0];
                        src_r[i] = src_frames[i][1];
                    }
                    for ((dst_l, dst_r), (&sl, &sr)) in tr_l[..n]
                        .iter_mut()
                        .zip(&mut tr_r[..n])
                        .zip(src_l[..n].iter().zip(&src_r[..n]))
                    {
                        let sl_f = f32::from(sl);
                        let sr_f = f32::from(sr);
                        let left_0 = (sl_f * l0) as i16;
                        let left_1 = (sr_f * l1) as i16;
                        let right_0 = (sl_f * r0) as i16;
                        let right_1 = (sr_f * r1) as i16;
                        *dst_l = Sample::add_amp(left_0, left_1);
                        *dst_r = Sample::add_amp(right_0, right_1);
                    }
                } else {
                    for i in 0..n {
                        let [left_0, left_1] = src_frames[i].mul_amp(lt);
                        let [right_0, right_1] = src_frames[i].mul_amp(rt);
                        tr_l[i] = Sample::add_amp(left_0, left_1);
                        tr_r[i] = Sample::add_amp(right_0, right_1);
                    }
                }

                // Track per-voice range in `i16` domain when master volume is non-negative
                // (since `i16 -> T -> * volume -> f32` is monotonic), leaving the mix
                // accumulation loops free of float min/max reductions for vectorization.
                if volume_f32 >= 0.0 {
                    let mut lo_l = i16::MAX;
                    let mut hi_l = i16::MIN;
                    for &v in &tr_l[..n] {
                        lo_l = lo_l.min(v);
                        hi_l = hi_l.max(v);
                    }
                    let mut lo_r = i16::MAX;
                    let mut hi_r = i16::MIN;
                    for &v in &tr_r[..n] {
                        lo_r = lo_r.min(v);
                        hi_r = hi_r.max(v);
                    }
                    let min_l: f32 = Sample::mul_amp(lo_l.to_sample::<T>(), volume).to_sample();
                    let max_l: f32 = Sample::mul_amp(hi_l.to_sample::<T>(), volume).to_sample();
                    let min_r: f32 = Sample::mul_amp(lo_r.to_sample::<T>(), volume).to_sample();
                    let max_r: f32 = Sample::mul_amp(hi_r.to_sample::<T>(), volume).to_sample();
                    sound.range.0[0] = sound.range.0[0].min(min_l);
                    sound.range.0[1] = sound.range.0[1].min(min_r);
                    sound.range.1[0] = sound.range.1[0].max(max_l);
                    sound.range.1[1] = sound.range.1[1].max(max_r);

                    for (al, &vl) in acc_l[..n].iter_mut().zip(&tr_l[..n]) {
                        *al = al.add_amp(Sample::mul_amp(vl.to_sample::<T>(), volume));
                    }
                    for (ar, &vr) in acc_r[..n].iter_mut().zip(&tr_r[..n]) {
                        *ar = ar.add_amp(Sample::mul_amp(vr.to_sample::<T>(), volume));
                    }
                } else {
                    let mut min_l = sound.range.0[0];
                    let mut min_r = sound.range.0[1];
                    let mut max_l = sound.range.1[0];
                    let mut max_r = sound.range.1[1];
                    for i in 0..n {
                        let sl = Sample::mul_amp(tr_l[i].to_sample::<T>(), volume);
                        let sr = Sample::mul_amp(tr_r[i].to_sample::<T>(), volume);
                        let fl: f32 = sl.to_sample();
                        let fr: f32 = sr.to_sample();
                        min_l = min_l.min(fl);
                        min_r = min_r.min(fr);
                        max_l = max_l.max(fl);
                        max_r = max_r.max(fr);
                        acc_l[i] = acc_l[i].add_amp(sl);
                        acc_r[i] = acc_r[i].add_amp(sr);
                    }
                    sound.range = ([min_l, min_r], [max_l, max_r]);
                }
            }

            output_memory.push_planar(&acc_l[..chunk], &acc_r[..chunk]);

            if output_memory.pos == 0 || output_memory.pos == 1024 {
                for (_, sound) in sound_instances.iter_mut() {
                    sound.update_peak();
                }
            }

            let out_chunk = &mut output_buffer
                [frames_done * num_channels..(frames_done + chunk) * num_channels];
            if num_channels == 2 {
                for ((dst, &l), &r) in out_chunk
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(&acc_l[..chunk])
                    .zip(&acc_r[..chunk])
                {
                    dst[0] = l;
                    dst[1] = r;
                }
            } else if num_channels == 1 {
                out_chunk.copy_from_slice(&acc_l[..chunk]);
            } else {
                for ((buf_frame, &l), &r) in out_chunk
                    .chunks_exact_mut(num_channels)
                    .zip(&acc_l[..chunk])
                    .zip(&acc_r[..chunk])
                {
                    buf_frame[0] = l;
                    buf_frame[1] = r;
                }
            }

            frames_done += chunk;
        }

        // Remove all dead sounds.
        sound_instances.retain(|_, sound| sound.active);
    }

    pub fn get_sample_history(&self) -> [[f32; 2]; 1024] {
        let output_memory = self
            .output_memory
            .read()
            .expect("Cannot be called reentrant");

        *output_memory.get()
    }

    /// Registers an embedded SWF sound with the audio mixer.
    pub fn register_sound(&mut self, swf_sound: &swf::Sound) -> Result<SoundHandle, RegisterError> {
        // Slice off latency seek for MP3 data.
        let (skip_sample_frames, data) = if swf_sound.format.compression == AudioCompression::Mp3 {
            if swf_sound.data.len() < 2 {
                return Err(RegisterError::ShortMp3);
            }
            let skip_sample_frames = u16::from_le_bytes([swf_sound.data[0], swf_sound.data[1]]);
            (skip_sample_frames, &swf_sound.data[2..])
        } else {
            (0, swf_sound.data)
        };

        let sound = Sound {
            format: swf_sound.format.clone(),
            data: Arc::from(data),
            num_sample_frames: swf_sound.num_samples,
            skip_sample_frames,
        };
        Ok(self.sounds.insert(sound))
    }

    /// Registers an external MP3 with the audio mixer.
    #[cfg(feature = "mp3")]
    pub fn register_mp3(&mut self, data: &[u8]) -> Result<SoundHandle, DecodeError> {
        let data = Arc::from(data);
        // Validate that this is actually MP3 data, and calculate duration and sample rate.
        let metadata = decoders::mp3_metadata(&data)?;
        let sound = Sound {
            format: swf::SoundFormat {
                compression: AudioCompression::Mp3,
                sample_rate: metadata.sample_rate,
                is_stereo: true,
                is_16_bit: true,
            },
            data,
            num_sample_frames: metadata.num_sample_frames,
            skip_sample_frames: 0,
        };
        Ok(self.sounds.insert(sound))
    }

    #[cfg(not(feature = "mp3"))]
    pub fn register_mp3(&mut self, _data: &[u8]) -> Result<SoundHandle, DecodeError> {
        Err(decoders::Error::UnhandledCompression(AudioCompression::Mp3))
    }

    /// Starts a timeline audio stream.
    pub fn start_stream(
        &mut self,
        clip_data: SwfSlice,
        stream_info: &swf::SoundStreamHead,
    ) -> Result<SoundInstanceHandle, DecodeError> {
        // The audio data for stream sounds is distributed among the frames of a
        // movie clip. The stream tag reader will parse through the SWF and
        // feed the decoder audio data on the fly.
        let stream = self.make_stream_from_swf_slice(stream_info, clip_data)?;

        let mut sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        let handle = sound_instances.insert(SoundInstance::new_stream(stream));
        Ok(handle)
    }

    /// Starts a sound.
    ///
    /// The sound must have been registered using `AudioMixer::register_sound`.
    pub fn start_sound(
        &mut self,
        sound_handle: SoundHandle,
        settings: &swf::SoundInfo,
    ) -> Result<SoundInstanceHandle, DecodeError> {
        let sound = &self.sounds[sound_handle];
        let data = Cursor::new(ArcAsRef(Arc::clone(&sound.data)));
        // Create a stream that decodes and resamples the sound.
        let stream = if sound.skip_sample_frames == 0
            && settings.in_sample.is_none()
            && settings.out_sample.is_none()
            && settings.num_loops <= 1
            && settings.envelope.is_none()
        {
            // For simple event sounds, use a standard decoder stream.
            self.make_stream_from_simple_event_sound(&sound.format, data)?
        } else {
            // For event sounds with envelopes/other properties, wrap it in `EventSoundStream`.
            self.make_stream_from_event_sound(sound, settings, data)?
        };

        // Add sound instance to active list.
        let mut sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        let handle = sound_instances.insert(SoundInstance::new_sound(sound_handle, stream));
        Ok(handle)
    }

    /// Starts a `Substream` backed audio stream.
    pub fn start_substream(
        &mut self,
        stream_data: Substream,
        stream_info: &SoundStreamInfo,
    ) -> Result<SoundInstanceHandle, DecodeError> {
        // The audio data for substream sounds is already de-multiplexed by the
        // caller. The substream tag reader will feed the decoder audio data
        // from each chunk.
        let stream = self.make_stream_from_buffer_substream(stream_info, stream_data)?;

        let mut sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        let handle = sound_instances.insert(SoundInstance::new_stream(stream));
        Ok(handle)
    }

    /// Stops a playing sound instance.
    pub fn stop_sound(&mut self, sound: SoundInstanceHandle) {
        let mut sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        sound_instances.remove(sound);
    }

    pub fn stop_all_sounds(&mut self) {
        let mut sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        sound_instances.clear();
    }

    /// Returns the position of a playing sound in milliseconds.
    ///
    ////// Returns `None` if the sound is no longer playing.
    pub fn get_sound_position(&self, instance: SoundInstanceHandle) -> Option<f64> {
        let sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        sound_instances.get(instance).map(|instance| {
            // Get the current sample position from the underlying audio source.
            let num_sample_frames: f64 = instance.stream.source_position().into();
            let sample_rate: f64 = instance.stream.source_sample_rate().into();
            num_sample_frames * 1000.0 / sample_rate
        })
    }

    pub fn get_sound_peak(&self, instance: SoundInstanceHandle) -> Option<[f32; 2]> {
        let sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        sound_instances.get(instance).map(|instance| instance.peak)
    }

    /// Returns the duration of a registered sound.
    ///
    /// Returns `None` if the sound is not registered or invalid.
    pub fn get_sound_duration(&self, sound: SoundHandle) -> Option<FloatDuration> {
        if let Some(sound) = self.sounds.get(sound) {
            // AS duration does not subtract `skip_sample_frames`.
            let num_sample_frames: f64 = sound.num_sample_frames.into();
            let sample_rate: f64 = sound.format.sample_rate.into();
            let ms = num_sample_frames * 1000.0 / sample_rate;
            Some(FloatDuration::from_millis(ms))
        } else {
            None
        }
    }

    pub fn get_sound_size(&self, sound: SoundHandle) -> Option<u32> {
        self.sounds.get(sound).map(|s| s.data.len() as u32)
    }

    pub fn get_sound_format(&self, sound: SoundHandle) -> Option<&swf::SoundFormat> {
        self.sounds.get(sound).map(|s| &s.format)
    }

    /// Sets the sound transform for the given playing sound.
    pub fn set_sound_transform(
        &mut self,
        instance: SoundInstanceHandle,
        transform: SoundTransform,
    ) {
        let mut sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        if let Some(instance) = sound_instances.get_mut(instance) {
            instance.left_transform = [transform.left_to_left, transform.right_to_left];
            instance.right_transform = [transform.left_to_right, transform.right_to_right];
        }
    }

    pub fn volume(&self) -> f32 {
        *self.volume.read().expect("Cannot be called reentrant")
    }

    pub fn set_volume(&mut self, volume: f32) {
        *self.volume.write().expect("Cannot be called reentrant") = volume
    }
}

/// A thread-safe proxy to the main `AudioMixer`, allowing for mixing audio from a different thread.
///
/// An `AudioMixerProxy` can be created via `AudioMixer::proxy`. The proxy can be sent to another thread
/// to perform audio mixing on a different thread.
pub struct AudioMixerProxy {
    /// The list of actively playing sound instances.
    sound_instances: Arc<Mutex<SlotMap<SoundInstanceHandle, SoundInstance>>>,

    /// The master volume of the audio from [0.0, 1.0].
    volume: Arc<RwLock<f32>>,

    /// The number of channels in the output stream. Must be 1 or 2.
    num_output_channels: u8,

    output_memory: Arc<RwLock<CircBuf>>,
}

impl AudioMixerProxy {
    /// Mixes audio into the given `output_buffer`.
    ///
    /// All playing sound instances will be sampled and mixed to fill `output_buffer`.
    /// `output_buffer` is expected to be in 2-channel interleaved format.
    pub fn mix<'a, T>(&self, output_buffer: &mut [T])
    where
        T: 'a
            + Default
            + dasp::Sample<Signed = T>
            + dasp::sample::ToSample<f32>
            + dasp::sample::FromSample<i16>,
    {
        let mut sound_instances = self
            .sound_instances
            .lock()
            .expect("Cannot be called reentrant");
        let volume = *self.volume.read().expect("Cannot be called reentrant");
        let mut output_memory = self
            .output_memory
            .write()
            .expect("Cannot be called reentrant");
        AudioMixer::mix_audio::<T>(
            &mut sound_instances,
            volume,
            self.num_output_channels,
            output_buffer,
            &mut output_memory,
        )
    }
}

/// A dummy wrapper struct to implement `AsRef<[u8]>` for `Arc<Vec<u8>>`.
/// Not having this trait causes problems when trying to use `Cursor<Vec<u8>>`.
struct ArcAsRef(Arc<[u8]>);

impl AsRef<[u8]> for ArcAsRef {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Default for ArcAsRef {
    fn default() -> Self {
        ArcAsRef(Arc::new([]))
    }
}

/// A stream for event sound instances with custom envelopes, start/end point, or loop settings.
struct EventSoundStream {
    decoder: Box<dyn SeekableDecoder>,
    num_loops: u16,
    start_sample_frame: u32,
    end_sample_frame: Option<u32>,
    cur_sample_frame: u32,
    skip_sample_frames: u32,
    is_exhausted: bool,
}

impl EventSoundStream {
    fn new_with_settings(
        decoder: Box<dyn SeekableDecoder>,
        settings: &swf::SoundInfo,
        num_sample_frames: u32,
        skip_sample_frames: u16,
    ) -> Self {
        let skip_sample_frames: u32 = skip_sample_frames.into();
        let sample_divisor = 44100.0 / f64::from(decoder.sample_rate());
        let start_sample_frame = (f64::from(settings.in_sample.unwrap_or(0)) / sample_divisor)
            as u32
            + skip_sample_frames;
        let end_sample_frame = settings
            .out_sample
            .map(|n| (f64::from(n) / sample_divisor) as u32)
            .unwrap_or(num_sample_frames)
            + skip_sample_frames;

        let mut stream = Self {
            decoder,
            num_loops: settings.num_loops,
            start_sample_frame,
            end_sample_frame: Some(end_sample_frame),
            cur_sample_frame: start_sample_frame,
            skip_sample_frames,
            is_exhausted: false,
        };
        stream.next_loop();
        stream
    }

    /// Resets the decoder to the start point of the loop.
    fn next_loop(&mut self) {
        if self.num_loops > 0 {
            self.num_loops -= 1;
            self.decoder.seek_to_sample_frame(self.start_sample_frame);
            self.cur_sample_frame = self.start_sample_frame;
        } else {
            self.is_exhausted = true;
        }
    }
}

impl dasp::signal::Signal for EventSoundStream {
    type Frame = [i16; 2];

    #[inline]
    fn next(&mut self) -> Self::Frame {
        // Loop the sound if necessary, and get the next frame.
        if !self.is_exhausted {
            if let Some(frame) = self.decoder.next() {
                self.cur_sample_frame += 1;
                if let Some(end) = self.end_sample_frame
                    && self.cur_sample_frame > end
                {
                    self.next_loop();
                }
                frame
            } else {
                self.next_loop();
                self.next()
            }
        } else {
            [0, 0]
        }
    }

    #[inline]
    fn is_exhausted(&self) -> bool {
        self.is_exhausted
    }
}

impl Stream for EventSoundStream {
    #[inline]
    fn source_position(&self) -> u32 {
        self.cur_sample_frame
            .saturating_sub(self.skip_sample_frames)
    }

    #[inline]
    fn source_sample_rate(&self) -> u16 {
        self.decoder.sample_rate()
    }

    fn fill_frames(&mut self, buf: &mut [[i16; 2]]) -> usize {
        let mut written = 0;
        while written < buf.len() && !self.is_exhausted {
            let rem = buf.len() - written;
            let want = match self.end_sample_frame {
                Some(end) => rem.min(end.saturating_sub(self.cur_sample_frame) as usize + 1),
                None => rem,
            };
            let n = self.decoder.fill_frames(&mut buf[written..written + want]);
            self.cur_sample_frame += n as u32;
            written += n;
            if n < want {
                self.next_loop();
                if self.is_exhausted {
                    buf[written] = [0, 0];
                    written += 1;
                    break;
                }
            } else if let Some(end) = self.end_sample_frame
                && self.cur_sample_frame > end
            {
                self.next_loop();
            }
        }
        written
    }
}

/// A stream that linearly resamples a source stream to the output sample rate,
/// using a block pass-through when source and target rates match.
struct ResamplerStream<S: Stream> {
    source: S,
    left: [i16; 2],
    right: [i16; 2],
    interpolation_value: f64,
    source_to_target_ratio: f64,
}

impl<S: Stream> ResamplerStream<S> {
    fn new(mut source: S, output_sample_rate: u32) -> Self {
        let left = source.next();
        let right = source.next();
        let ratio = f64::from(source.source_sample_rate()) / f64::from(output_sample_rate);
        assert!(
            ratio > 0.0,
            "We can't yield any frames at 0 times a second!"
        );
        Self {
            source,
            left,
            right,
            interpolation_value: 0.0,
            source_to_target_ratio: ratio,
        }
    }

    #[inline]
    fn interpolate_pair(left: [i16; 2], right: [i16; 2], x: f64) -> [i16; 2] {
        use dasp::Sample;
        let l0 = left[0].to_sample::<f64>();
        let r0 = right[0].to_sample::<f64>();
        let l1 = left[1].to_sample::<f64>();
        let r1 = right[1].to_sample::<f64>();
        [
            ((r0 - l0) * x + l0).to_sample(),
            ((r1 - l1) * x + l1).to_sample(),
        ]
    }
}

impl<S: Stream> Stream for ResamplerStream<S> {
    #[inline]
    fn source_position(&self) -> u32 {
        self.source.source_position()
    }

    #[inline]
    fn source_sample_rate(&self) -> u16 {
        self.source.source_sample_rate()
    }

    fn fill_frames(&mut self, buf: &mut [[i16; 2]]) -> usize {
        if buf.is_empty() {
            return 0;
        }

        // Exact 1:1 sample rate fast path: no interpolation needed.
        if self.source_to_target_ratio == 1.0 {
            let mut written = 0;
            if self.interpolation_value == 0.0 {
                buf[0] = self.left;
                self.interpolation_value = 1.0;
                written = 1;
            }
            if written == buf.len() || self.source.is_exhausted() {
                return written;
            }
            if self.interpolation_value == 1.0 {
                let rem = &mut buf[written..];
                let old_right = self.right;
                let pulled = self.source.fill_frames(rem);
                if pulled == 0 {
                    return written;
                }
                let new_right = rem[pulled - 1];
                rem.copy_within(0..pulled - 1, 1);
                rem[0] = old_right;
                self.left = rem[pulled - 1];
                self.right = new_right;
                return written + pulled;
            }
        }

        // Exact 2x upsampling fast path (e.g. 22.05 kHz -> 44.1 kHz, 11.025 kHz -> 22.05 kHz):
        // since 32768 and 0.5 are exact powers of 2 in f64, `((r - l) * 0.5 + l)` truncated to i16
        // is bit-identical to `((i32::from(l) + i32::from(r)) / 2) as i16` for all i16 inputs.
        if self.source_to_target_ratio == 0.5
            && (self.interpolation_value == 0.0
                || self.interpolation_value == 0.5
                || self.interpolation_value == 1.0)
        {
            const SRC_CHUNK: usize = 128;
            let mut src_buf = [[0i16; 2]; SRC_CHUNK];
            let mut written = 0;
            let mut interp = self.interpolation_value;
            let mut left = self.left;
            let mut right = self.right;

            while written < buf.len() {
                if interp == 0.0 {
                    buf[written] = left;
                    interp = 0.5;
                    written += 1;
                    if written == buf.len() {
                        break;
                    }
                }
                if interp == 0.5 {
                    buf[written] = [
                        ((i32::from(left[0]) + i32::from(right[0])) / 2) as i16,
                        ((i32::from(left[1]) + i32::from(right[1])) / 2) as i16,
                    ];
                    interp = 1.0;
                    written += 1;
                    if written == buf.len() {
                        break;
                    }
                }
                // `interp == 1.0`: need new source frames.
                if self.source.is_exhausted() {
                    break;
                }
                let rem_out = buf.len() - written;
                let want_src = rem_out.div_ceil(2).min(SRC_CHUNK);
                let pulled = self.source.fill_frames(&mut src_buf[..want_src]);
                if pulled == 0 {
                    break;
                }
                for &next_right in &src_buf[..pulled] {
                    left = right;
                    right = next_right;
                    buf[written] = left;
                    written += 1;
                    if written == buf.len() {
                        interp = 0.5;
                        break;
                    }
                    buf[written] = [
                        ((i32::from(left[0]) + i32::from(right[0])) / 2) as i16,
                        ((i32::from(left[1]) + i32::from(right[1])) / 2) as i16,
                    ];
                    written += 1;
                    interp = 1.0;
                }
            }

            self.left = left;
            self.right = right;
            self.interpolation_value = interp;
            return written;
        }

        // General linear resampling path with block-pulled source frames.
        const SRC_CHUNK: usize = 256;
        let mut src_buf = [[0i16; 2]; SRC_CHUNK];
        let mut written = 0;
        let ratio = self.source_to_target_ratio;
        let mut interp = self.interpolation_value;
        let mut left = self.left;
        let mut right = self.right;
        let mut left_f = [f64::from(left[0]), f64::from(left[1])];
        let mut diff_f = [
            f64::from(right[0]) - left_f[0],
            f64::from(right[1]) - left_f[1],
        ];

        while written < buf.len() {
            if self.source.is_exhausted() && interp >= 1.0 {
                break;
            }

            // Determine exact number of source advances for up to `buf.len() - written`
            // output frames, bounded so source pulls fit in `SRC_CHUNK`.
            let mut sim_interp = interp;
            let mut needed = 0usize;
            let mut out_plan = 0usize;
            let max_out = buf.len() - written;
            while out_plan < max_out {
                let mut adv = 0usize;
                let mut next_interp = sim_interp;
                while next_interp >= 1.0 {
                    adv += 1;
                    next_interp -= 1.0;
                }
                if needed + adv > SRC_CHUNK {
                    break;
                }
                needed += adv;
                sim_interp = next_interp + ratio;
                out_plan += 1;
            }

            // Handle extreme downsampling where a single output step needs > SRC_CHUNK advances.
            if out_plan == 0 {
                while interp >= 1.0 {
                    left = right;
                    right = self.source.next();
                    interp -= 1.0;
                }
                left_f = [f64::from(left[0]), f64::from(left[1])];
                diff_f = [
                    f64::from(right[0]) - left_f[0],
                    f64::from(right[1]) - left_f[1],
                ];
                buf[written] = [
                    (diff_f[0] * interp + left_f[0]) as i16,
                    (diff_f[1] * interp + left_f[1]) as i16,
                ];
                interp += ratio;
                written += 1;
                continue;
            }

            let pulled = if needed > 0 && !self.source.is_exhausted() {
                self.source.fill_frames(&mut src_buf[..needed])
            } else {
                0
            };
            let source_exhausted_after_pull = self.source.is_exhausted();
            let mut src_idx = 0usize;

            for _ in 0..out_plan {
                if src_idx >= pulled && source_exhausted_after_pull && interp >= 1.0 {
                    break;
                }
                let mut advanced = false;
                while interp >= 1.0 {
                    left = right;
                    right = if src_idx < pulled {
                        let f = src_buf[src_idx];
                        src_idx += 1;
                        f
                    } else {
                        [0, 0]
                    };
                    interp -= 1.0;
                    advanced = true;
                }
                if advanced {
                    left_f = [f64::from(left[0]), f64::from(left[1])];
                    diff_f = [
                        f64::from(right[0]) - left_f[0],
                        f64::from(right[1]) - left_f[1],
                    ];
                }
                buf[written] = [
                    (diff_f[0] * interp + left_f[0]) as i16,
                    (diff_f[1] * interp + left_f[1]) as i16,
                ];
                interp += ratio;
                written += 1;
            }

            if source_exhausted_after_pull && src_idx >= pulled && interp >= 1.0 {
                break;
            }
        }

        self.left = left;
        self.right = right;
        self.interpolation_value = interp;
        written
    }
}

impl<S: Stream> dasp::signal::Signal for ResamplerStream<S> {
    type Frame = [i16; 2];

    #[inline]
    fn next(&mut self) -> [i16; 2] {
        while self.interpolation_value >= 1.0 {
            self.left = self.right;
            self.right = self.source.next();
            self.interpolation_value -= 1.0;
        }
        let out = Self::interpolate_pair(self.left, self.right, self.interpolation_value);
        self.interpolation_value += self.source_to_target_ratio;
        out
    }

    #[inline]
    fn is_exhausted(&self) -> bool {
        self.source.is_exhausted() && self.interpolation_value >= 1.0
    }
}

/// A stream that multiples a source stream by an amplitude stream to produce an enveloped stream.
struct MulAmpStream<S, E>
where
    S: Stream,
    E: dasp::signal::Signal<Frame = [f32; 2]> + Send + Sync,
{
    stream: S,
    envelope: E,
}

impl<S, E> MulAmpStream<S, E>
where
    S: Stream,
    E: dasp::signal::Signal<Frame = [f32; 2]> + Send + Sync,
{
    fn new(stream: S, envelope: E) -> Self {
        Self { stream, envelope }
    }
}

impl<S, E> Stream for MulAmpStream<S, E>
where
    S: Stream,
    E: dasp::signal::Signal<Frame = [f32; 2]> + Send + Sync,
{
    #[inline]
    fn source_position(&self) -> u32 {
        self.stream.source_position()
    }

    #[inline]
    fn source_sample_rate(&self) -> u16 {
        self.stream.source_sample_rate()
    }

    fn fill_frames(&mut self, buf: &mut [[i16; 2]]) -> usize {
        if self.envelope.is_exhausted() {
            return 0;
        }
        let n = self.stream.fill_frames(buf);
        let mut written = 0;
        for frame in &mut buf[..n] {
            if self.envelope.is_exhausted() {
                break;
            }
            *frame = dasp::frame::Frame::mul_amp(*frame, self.envelope.next());
            written += 1;
        }
        written
    }
}

impl<S, E> dasp::signal::Signal for MulAmpStream<S, E>
where
    S: Stream,
    E: dasp::signal::Signal<Frame = [f32; 2]> + Send + Sync,
{
    type Frame = [i16; 2];

    #[inline]
    fn next(&mut self) -> Self::Frame {
        dasp::frame::Frame::mul_amp(self.stream.next(), self.envelope.next())
    }

    #[inline]
    fn is_exhausted(&self) -> bool {
        self.stream.is_exhausted() || self.envelope.is_exhausted()
    }
}

/// A signal that represents the sound envelope for an event sound.
/// The sound stream gets multiplied by the envelope for volume/panning effects.
struct EnvelopeSignal {
    /// Iterator through the envelope points specified in the SWF file.
    envelope: std::vec::IntoIter<swf::SoundEnvelopePoint>,

    /// The starting envelope point.
    prev_point: swf::SoundEnvelopePoint,

    /// The ending envelope point.
    next_point: swf::SoundEnvelopePoint,

    /// The current sample index.
    cur_sample: u32,
}

impl EnvelopeSignal {
    fn new(envelope: &[swf::SoundEnvelopePoint], output_sample_rate: u32) -> Self {
        // Envelope samples are always in 44.1KHz.
        const ENVELOPE_SAMPLE_RATE: u32 = 44100;

        // Scale the envelope points from 44.1KHz to the output rate.
        let scale = f64::from(output_sample_rate) / f64::from(ENVELOPE_SAMPLE_RATE);
        let mut envelope = envelope
            .iter()
            .map(|pt| swf::SoundEnvelopePoint {
                sample: (f64::from(pt.sample) * scale) as u32,
                ..*pt
            })
            .collect::<swf::SoundEnvelope>()
            .into_iter();
        let first_point = envelope.next().unwrap_or(swf::SoundEnvelopePoint {
            sample: 0,
            left_volume: 1.0,
            right_volume: 1.0,
        });
        Self {
            // The initial volume is the first point's volume.
            prev_point: swf::SoundEnvelopePoint {
                sample: 0,
                left_volume: first_point.left_volume,
                right_volume: first_point.right_volume,
            },
            next_point: first_point,
            cur_sample: 0,
            envelope,
        }
    }
}

impl dasp::signal::Signal for EnvelopeSignal {
    type Frame = [f32; 2];

    fn next(&mut self) -> Self::Frame {
        // Calculate interpolated volume.
        let out = if self.prev_point.sample < self.next_point.sample {
            let a: f64 = (self.cur_sample - self.prev_point.sample).into();
            let b: f64 = (self.next_point.sample - self.prev_point.sample).into();
            let lerp = a / b;
            let interpolator = dasp::interpolate::linear::Linear::new(
                [self.prev_point.left_volume, self.prev_point.right_volume],
                [self.next_point.left_volume, self.next_point.right_volume],
            );
            use dasp::interpolate::Interpolator;
            interpolator.interpolate(lerp)
        } else {
            [self.next_point.left_volume, self.next_point.right_volume]
        };

        // Update envelope endpoints.
        self.cur_sample = self.cur_sample.saturating_add(1);
        while self.cur_sample > self.next_point.sample {
            self.prev_point = self.next_point.clone();
            self.next_point = self.envelope.next().unwrap_or(swf::SoundEnvelopePoint {
                sample: u32::MAX,
                left_volume: self.prev_point.left_volume,
                right_volume: self.prev_point.right_volume,
            });

            if self.prev_point.sample > self.next_point.sample {
                self.next_point.sample = self.prev_point.sample;
                tracing::error!("Invalid sound envelope; sample indices are out of order");
            }
        }

        out
    }

    fn is_exhausted(&self) -> bool {
        false
    }
}

#[macro_export]
macro_rules! impl_audio_mixer_backend {
    ($mixer:ident) => {
        #[inline]
        fn register_sound(&mut self, swf_sound: &swf::Sound) -> Result<SoundHandle, RegisterError> {
            self.$mixer.register_sound(swf_sound)
        }

        #[inline]
        fn register_mp3(&mut self, data: &[u8]) -> Result<SoundHandle, DecodeError> {
            self.$mixer.register_mp3(data)
        }

        #[inline]
        fn start_stream(
            &mut self,
            clip_data: $crate::tag_utils::SwfSlice,
            stream_info: &swf::SoundStreamHead,
        ) -> Result<SoundInstanceHandle, DecodeError> {
            self.$mixer.start_stream(clip_data, stream_info)
        }

        #[inline]
        fn start_sound(
            &mut self,
            sound_handle: SoundHandle,
            settings: &swf::SoundInfo,
        ) -> Result<SoundInstanceHandle, DecodeError> {
            self.$mixer.start_sound(sound_handle, settings)
        }

        #[inline]
        fn start_substream(
            &mut self,
            stream_data: ruffle_core::backend::audio::Substream,
            stream_info: &SoundStreamInfo,
        ) -> Result<SoundInstanceHandle, DecodeError> {
            self.$mixer.start_substream(stream_data, stream_info)
        }

        #[inline]
        fn stop_sound(&mut self, sound: SoundInstanceHandle) {
            self.$mixer.stop_sound(sound)
        }

        #[inline]
        fn stop_all_sounds(&mut self) {
            self.$mixer.stop_all_sounds()
        }

        #[inline]
        fn get_sound_position(&self, instance: SoundInstanceHandle) -> Option<f64> {
            self.$mixer.get_sound_position(instance)
        }

        #[inline]
        fn get_sound_duration(&self, sound: SoundHandle) -> Option<$crate::FloatDuration> {
            self.$mixer.get_sound_duration(sound)
        }

        #[inline]
        fn get_sound_size(&self, sound: SoundHandle) -> Option<u32> {
            self.$mixer.get_sound_size(sound)
        }

        #[inline]
        fn get_sound_format(&self, sound: SoundHandle) -> Option<&swf::SoundFormat> {
            self.$mixer.get_sound_format(sound)
        }

        #[inline]
        fn set_sound_transform(
            &mut self,
            instance: SoundInstanceHandle,
            transform: SoundTransform,
        ) {
            self.$mixer.set_sound_transform(instance, transform)
        }

        #[inline]
        fn get_sound_peak(&mut self, instance: SoundInstanceHandle) -> Option<[f32; 2]> {
            self.$mixer.get_sound_peak(instance)
        }

        #[inline]
        fn volume(&self) -> f32 {
            self.$mixer.volume()
        }

        #[inline]
        fn set_volume(&mut self, volume: f32) {
            self.$mixer.set_volume(volume)
        }

        fn get_sample_history(&self) -> [[f32; 2]; 1024] {
            self.$mixer.get_sample_history()
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use dasp::signal::Signal;
    use swf::{Sound, SoundEnvelopePoint, SoundEvent, SoundFormat, SoundInfo};

    fn default_sound_info() -> SoundInfo {
        SoundInfo {
            event: SoundEvent::Event,
            in_sample: None,
            out_sample: None,
            num_loops: 1,
            envelope: None,
        }
    }

    fn gen_pcm16(frames: usize, stereo: bool, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let samples = frames * if stereo { 2 } else { 1 };
        let mut out = Vec::with_capacity(samples * 2);
        for i in 0..samples {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sample = if i % 199 == 0 {
                if (i / 199) % 2 == 0 { 24000 } else { -24000 }
            } else {
                ((s >> 48) as i16) / 6
            };
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }

    fn pcm16_to_frames(bytes: &[u8]) -> Vec<[i16; 2]> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                [
                    i16::from_le_bytes([c[0], c[1]]),
                    i16::from_le_bytes([c[2], c[3]]),
                ]
            })
            .collect()
    }

    /// Independent scalar per-frame reference matching `AudioMixer::mix_audio` for 1:1 streams.
    fn ref_mix_1to1<T>(
        voices: &[Vec<[i16; 2]>],
        transforms: &[SoundTransform],
        volume: f32,
        total_frames: usize,
    ) -> (Vec<T>, [[f32; 2]; 1024], Vec<[f32; 2]>)
    where
        T: Default
            + Copy
            + dasp::Sample<Signed = T>
            + dasp::sample::ToSample<f32>
            + dasp::sample::FromSample<i16>,
    {
        use dasp::{Sample, frame::Frame};
        let vol: T::Float = ((10_f32.powf(81_f32.log10() * volume) - 1.0) / 80.0).to_sample();
        let mut out = vec![T::EQUILIBRIUM; total_frames * 2];
        let mut mem = [[0.0f32; 2]; 2048];
        let mut pos = 0usize;
        let mut ranges = vec![([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]); voices.len()];
        let mut peaks = vec![[0.0f32; 2]; voices.len()];

        for f in 0..total_frames {
            let mut acc = [T::EQUILIBRIUM; 2];
            for (vi, pcm) in voices.iter().enumerate() {
                if f < pcm.len() {
                    let s = pcm[f];
                    let t = &transforms[vi];
                    let [l0, l1] = s.mul_amp([t.left_to_left, t.right_to_left]);
                    let [r0, r1] = s.mul_amp([t.left_to_right, t.right_to_right]);
                    let sf: [T; 2] = [
                        Sample::mul_amp(Sample::add_amp(l0, l1).to_sample::<T>(), vol),
                        Sample::mul_amp(Sample::add_amp(r0, r1).to_sample::<T>(), vol),
                    ];
                    ranges[vi].0[0] = ranges[vi].0[0].min(sf[0].to_sample());
                    ranges[vi].0[1] = ranges[vi].0[1].min(sf[1].to_sample());
                    ranges[vi].1[0] = ranges[vi].1[0].max(sf[0].to_sample());
                    ranges[vi].1[1] = ranges[vi].1[1].max(sf[1].to_sample());
                    acc = acc.add_amp(sf);
                }
            }
            mem[pos] = [acc[0].to_sample(), acc[1].to_sample()];
            pos = (pos + 1) % 2048;
            if pos == 0 || pos == 1024 {
                for vi in 0..voices.len() {
                    peaks[vi] = [
                        (ranges[vi].1[0] - ranges[vi].0[0]) / 2.0,
                        (ranges[vi].1[1] - ranges[vi].0[1]) / 2.0,
                    ];
                    ranges[vi] = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
                }
            }
            out[2 * f] = acc[0];
            out[2 * f + 1] = acc[1];
        }
        let hist: [[f32; 2]; 1024] = if pos < 1024 {
            mem[1024..2048].try_into().unwrap()
        } else {
            mem[0..1024].try_into().unwrap()
        };
        (out, hist, peaks)
    }

    #[test]
    fn mix_audio_f32_and_i16_matches_scalar_reference() {
        let transforms = vec![
            // Identity transform fast path
            SoundTransform {
                left_to_left: 1.0,
                left_to_right: 0.0,
                right_to_left: 0.0,
                right_to_right: 1.0,
            },
            // Diagonal volume/pan fast path (normal gains)
            SoundTransform {
                left_to_left: 0.45,
                left_to_right: 0.0,
                right_to_left: 0.0,
                right_to_right: 0.35,
            },
            // Full 2x2 stereo matrix (normal gains)
            SoundTransform {
                left_to_left: 0.3,
                left_to_right: 0.15,
                right_to_left: -0.1,
                right_to_right: 0.25,
            },
            // Diagonal subnormal gain fallback
            SoundTransform {
                left_to_left: 1e-35,
                left_to_right: 0.0,
                right_to_left: 0.0,
                right_to_right: 0.2,
            },
            // General 2x2 with subnormal fallback
            SoundTransform {
                left_to_left: 1e-35,
                left_to_right: 0.1,
                right_to_left: 0.05,
                right_to_right: 0.2,
            },
        ];
        let lens = [2600usize, 1024, 513, 2600, 2600];
        let voice_bytes: Vec<Vec<u8>> = lens
            .iter()
            .enumerate()
            .map(|(i, &len)| gen_pcm16(len, true, 500 + i as u64))
            .collect();
        let ref_voices: Vec<Vec<[i16; 2]>> =
            voice_bytes.iter().map(|b| pcm16_to_frames(b)).collect();

        // Check f32 output (0 ULP exact) across irregular mix chunk boundaries crossing 1024 & 2048.
        {
            let mut mixer = AudioMixer::new(2, 44100);
            mixer.set_volume(0.75);
            let mut insts = Vec::new();
            for (i, bytes) in voice_bytes.iter().enumerate() {
                let s = Sound {
                    id: i as u16,
                    format: SoundFormat {
                        compression: AudioCompression::Uncompressed,
                        sample_rate: 44100,
                        is_stereo: true,
                        is_16_bit: true,
                    },
                    num_samples: lens[i] as u32,
                    data: bytes,
                };
                let h = mixer.register_sound(&s).unwrap();
                let inst = mixer.start_sound(h, &default_sound_info()).unwrap();
                mixer.set_sound_transform(inst, transforms[i].clone());
                insts.push(inst);
            }
            let mut out = vec![0.0f32; 2500 * 2];
            mixer.mix(&mut out[0..350 * 2]);
            mixer.mix(&mut out[350 * 2..1050 * 2]);
            mixer.mix(&mut out[1050 * 2..2500 * 2]);

            let (ref_out, ref_hist, ref_peaks) =
                ref_mix_1to1::<f32>(&ref_voices, &transforms, 0.75, 2500);
            for (i, (a, b)) in out.iter().zip(&ref_out).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "f32 diff at sample {i}");
            }
            let hist = mixer.get_sample_history();
            for i in 0..1024 {
                assert_eq!(hist[i][0].to_bits(), ref_hist[i][0].to_bits());
                assert_eq!(hist[i][1].to_bits(), ref_hist[i][1].to_bits());
            }
            assert_eq!(mixer.get_sound_peak(insts[0]).unwrap(), ref_peaks[0]);
            assert_eq!(mixer.get_sound_peak(insts[3]).unwrap(), ref_peaks[3]);
            assert_eq!(mixer.get_sound_peak(insts[4]).unwrap(), ref_peaks[4]);
            assert!(mixer.get_sound_position(insts[1]).is_none());
            assert!(mixer.get_sound_position(insts[2]).is_none());
        }

        // Check i16 output (0 LSB exact).
        {
            let mut mixer = AudioMixer::new(2, 44100);
            mixer.set_volume(0.6);
            for (i, bytes) in voice_bytes.iter().enumerate() {
                let s = Sound {
                    id: i as u16,
                    format: SoundFormat {
                        compression: AudioCompression::Uncompressed,
                        sample_rate: 44100,
                        is_stereo: true,
                        is_16_bit: true,
                    },
                    num_samples: lens[i] as u32,
                    data: bytes,
                };
                let h = mixer.register_sound(&s).unwrap();
                let inst = mixer.start_sound(h, &default_sound_info()).unwrap();
                mixer.set_sound_transform(inst, transforms[i].clone());
            }
            let mut out = vec![0i16; 2100 * 2];
            mixer.mix(&mut out[0..333 * 2]);
            mixer.mix(&mut out[333 * 2..1024 * 2]);
            mixer.mix(&mut out[1024 * 2..2100 * 2]);

            let (ref_out, ref_hist, _) = ref_mix_1to1::<i16>(&ref_voices, &transforms, 0.6, 2100);
            assert_eq!(out, ref_out);
            let hist = mixer.get_sample_history();
            for i in 0..1024 {
                assert_eq!(hist[i][0].to_bits(), ref_hist[i][0].to_bits());
                assert_eq!(hist[i][1].to_bits(), ref_hist[i][1].to_bits());
            }
        }
    }

    #[test]
    fn resampler_fill_frames_matches_dasp_converter() {
        let test_cases = [
            (44100u16, 44100u32, 0usize),
            (44100, 44100, 1),
            (44100, 44100, 2),
            (44100, 44100, 3),
            (44100, 44100, 513),
            (22050, 44100, 0),
            (22050, 44100, 1),
            (22050, 44100, 2),
            (22050, 44100, 300),
            (44100, 48000, 400),
            (11025, 44100, 200),
            (44100, 22050, 500),
            (44100, 11025, 500),
        ];

        for &(src_rate, out_rate, len) in &test_cases {
            let mut bytes = gen_pcm16(len, true, 777 + u64::from(src_rate) + len as u64);
            // Inject extreme/negative-odd pairs for 2x averaging verification.
            if bytes.len() >= 16 {
                bytes[0..4].copy_from_slice(&[0xff, 0xff, 0x00, 0x80]); // [-1, i16::MIN]
                bytes[4..8].copy_from_slice(&[0x00, 0x00, 0xff, 0x7f]); // [0, i16::MAX]
            }

            let make_src = || {
                DecoderStream::new(PcmDecoder::new(
                    Cursor::new(bytes.clone()),
                    true,
                    src_rate,
                    true,
                ))
            };

            // Reference: original `dasp::signal::interpolate::Converter` + `Linear`
            let mut ref_src = make_src();
            let l = ref_src.next();
            let r = ref_src.next();
            let mut conv = dasp::signal::interpolate::Converter::from_hz_to_hz(
                ref_src,
                dasp::interpolate::linear::Linear::new(l, r),
                f64::from(src_rate),
                f64::from(out_rate),
            );
            let mut expected = Vec::new();
            while !conv.is_exhausted() {
                expected.push(conv.next());
            }
            let expected_pos = conv.source().source_position();

            // Optimized: `ResamplerStream::fill_frames()` with irregular chunk sizes
            let mut resampler = ResamplerStream::new(make_src(), out_rate);
            let mut actual = Vec::new();
            let chunks = [1usize, 3, 7, 16, 255, 256, 300];
            let mut ci = 0;
            while !resampler.is_exhausted() {
                let sz = chunks[ci % chunks.len()];
                ci += 1;
                let mut buf = vec![[0i16; 2]; sz];
                let n = resampler.fill_frames(&mut buf);
                actual.extend_from_slice(&buf[..n]);
                if n < sz {
                    break;
                }
            }
            assert!(
                resampler.is_exhausted(),
                "should be exhausted src={src_rate} out={out_rate} len={len}"
            );
            assert_eq!(
                actual, expected,
                "resampler mismatch src={src_rate} out={out_rate} len={len}"
            );
            assert_eq!(
                resampler.source_position(),
                expected_pos,
                "source_position mismatch src={src_rate} out={out_rate} len={len}"
            );
        }
    }

    #[test]
    fn mix_audio_exhaustion_boundary_and_channel_layouts() {
        // Exact boundary exhaustion: a 256-frame sound mixed for exactly 256 frames
        // remains alive until the next mix() call observes `is_exhausted()`.
        let bytes = gen_pcm16(256, true, 123);
        let mut mixer = AudioMixer::new(2, 44100);
        let s = Sound {
            id: 1,
            format: SoundFormat {
                compression: AudioCompression::Uncompressed,
                sample_rate: 44100,
                is_stereo: true,
                is_16_bit: true,
            },
            num_samples: 256,
            data: &bytes,
        };
        let h = mixer.register_sound(&s).unwrap();
        let inst = mixer.start_sound(h, &default_sound_info()).unwrap();
        let mut buf = vec![0.0f32; 256 * 2];
        mixer.mix(&mut buf);
        assert!(mixer.get_sound_position(inst).is_some());
        let mut tail = vec![0.0f32; 2];
        mixer.mix(&mut tail);
        assert!(mixer.get_sound_position(inst).is_none());

        // 0-voice silence fast path over > 2048 frames clears output and sample history.
        let mut silent_out = vec![1.0f32; 2500 * 2];
        mixer.mix(&mut silent_out);
        assert!(silent_out.iter().all(|&x| x == 0.0));
        assert!(mixer.get_sample_history().iter().all(|&f| f == [0.0, 0.0]));

        // 6-channel layout preserves sentinel channels 2..6 while writing stereo to 0..2.
        let mut mixer6 = AudioMixer::new(6, 44100);
        let h6 = mixer6.register_sound(&s).unwrap();
        let _inst6 = mixer6.start_sound(h6, &default_sound_info()).unwrap();
        let mut out6 = vec![0.42f32; 300 * 6];
        mixer6.mix(&mut out6);
        for frame in out6.as_chunks::<6>().0 {
            assert_eq!(&frame[2..6], &[0.42, 0.42, 0.42, 0.42]);
        }

        // 1-channel layout matches left channel of 2-channel mix.
        let mut mixer1 = AudioMixer::new(1, 44100);
        let h1 = mixer1.register_sound(&s).unwrap();
        let _inst1 = mixer1.start_sound(h1, &default_sound_info()).unwrap();
        let mut out1 = vec![0.0f32; 300];
        mixer1.mix(&mut out1);
        for (i, &l) in out1.iter().enumerate() {
            assert_eq!(l.to_bits(), out6[i * 6].to_bits());
        }
    }

    #[test]
    fn event_sound_stream_loops_and_envelope_fill_frames_matches_next() {
        let bytes = gen_pcm16(800, true, 555);
        let fmt = SoundFormat {
            compression: AudioCompression::Uncompressed,
            sample_rate: 44100,
            is_stereo: true,
            is_16_bit: true,
        };
        let info = SoundInfo {
            event: SoundEvent::Event,
            in_sample: Some(50),
            out_sample: Some(300),
            num_loops: 3,
            envelope: Some(vec![
                SoundEnvelopePoint {
                    sample: 0,
                    left_volume: 0.2,
                    right_volume: 0.8,
                },
                SoundEnvelopePoint {
                    sample: 500,
                    left_volume: 0.9,
                    right_volume: 0.1,
                },
            ]),
        };

        let make_stream = || {
            let dec = Box::new(PcmDecoder::new(
                Cursor::new(ArcAsRef(Arc::from(bytes.as_slice()))),
                fmt.is_stereo,
                fmt.sample_rate,
                fmt.is_16_bit,
            ));
            let event_stream = EventSoundStream::new_with_settings(dec, &info, 800, 0);
            let resampled = ResamplerStream::new(event_stream, 44100);
            let env = EnvelopeSignal::new(info.envelope.as_deref().unwrap(), 44100);
            MulAmpStream::new(resampled, env)
        };

        let mut s_next = make_stream();
        let mut expected = Vec::new();
        while !s_next.is_exhausted() {
            expected.push(s_next.next());
        }

        let mut s_fill = make_stream();
        let mut actual = Vec::new();
        for &sz in &[17usize, 64, 256, 512, 512] {
            if s_fill.is_exhausted() {
                break;
            }
            let mut buf = vec![[0i16; 2]; sz];
            let n = s_fill.fill_frames(&mut buf);
            actual.extend_from_slice(&buf[..n]);
            if n < sz {
                break;
            }
        }
        assert!(s_fill.is_exhausted());
        assert_eq!(actual, expected);
    }
}
