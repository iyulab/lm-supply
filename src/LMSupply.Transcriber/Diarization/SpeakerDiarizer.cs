using System.Runtime.ExceptionServices;
using LMSupply.Exceptions;
using LMSupply.Inference;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LMSupply.Transcriber.Diarization;

/// <summary>A span of audio attributed to one speaker (0-based, stable within one recording).</summary>
internal readonly record struct DiarizedTurn(double Start, double End, int Speaker);

/// <summary>
/// Offline speaker diarization: pyannote segmentation-3.0 over 10 s windows (1 s step), one speaker embedding per
/// (window, local speaker), complete-linkage clustering with pyannote's small-cluster rule, then per-frame aggregation.
/// sherpa-onnx's offline pyannote diarization plus that rule; a recording of one window goes through the same
/// clustering, so a speaker count or threshold applies to short recordings too.
/// </summary>
internal sealed class SpeakerDiarizer : IAsyncDisposable
{
    internal const string SegmentationRepo = "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0";
    internal const string SegmentationFile = "model.onnx";
    internal const string EmbeddingRepo = "csukuangfj/speaker-embedding-models";
    internal const string EmbeddingFile = "wespeaker_en_voxceleb_resnet34_LM.onnx";

    private const int SampleRate = 16000;
    private const int WindowSize = 160000;          // 10 s — segmentation model metadata
    private const int WindowShift = WindowSize / 10; // 1 s
    private const int ReceptiveFieldShift = 270;
    private const int ReceptiveFieldSize = 991;
    private const int LocalSpeakers = 3;
    private const int MinActiveFrames = 10;
    private const double MinDurationOn = 0.3;
    private const double MinDurationOff = 0.5;

    /// <summary>
    /// Default cosine-distance cut for the WeSpeaker ResNet34 embeddings. sherpa-onnx uses 0.5. With the small-cluster
    /// rule (<see cref="AgglomerativeClustering"/>) a lower cut no longer turns a stray window into a speaker, and 0.4
    /// separates voices 0.5 merges (a second male voice; a third speaker of sherpa's four-speaker test recording)
    /// while one voice stays one speaker.
    /// </summary>
    public const float DefaultThreshold = 0.4f;

    // Powerset classes of segmentation-3.0: silence, {0}, {1}, {2}, {0,1}, {0,2}, {1,2}.
    private static readonly int[][] s_powerset = [[], [0], [1], [2], [0, 1], [0, 2], [1, 2]];

    private readonly InferenceSession _segmentation;
    private readonly InferenceSession _embedding;
    private readonly int _parallelRuns;
    private readonly KaldiFbank _fbank = new();

    /// <summary>
    /// True when both files would be opened from the cache without a request — the downloader's own rule in local-only
    /// mode (present, not an LFS pointer, and the length its manifest recorded). Never touches the network.
    /// </summary>
    public static async Task<bool> IsCachedAsync(string cacheDirectory, CancellationToken cancellationToken)
    {
        try
        {
            await FetchAsync(cacheDirectory, localFilesOnly: true, progress: null, cancellationToken);
            return true;
        }
        catch (ModelNotFoundException)
        {
            return false;
        }
    }

    /// <summary>Downloads both files into the cache (a no-op for what is cached), without creating a session.</summary>
    internal static Task DownloadAsync(string cacheDirectory, IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
        => DownloadAsync(cacheDirectory, localFilesOnly: false, progress, cancellationToken);

    /// <summary>
    /// <see cref="DownloadAsync(string, IProgress{DownloadProgress}?, CancellationToken)"/>, or with
    /// <paramref name="localFilesOnly"/> only confirms both files are cached (throws when one is not), making no request.
    /// </summary>
    internal static Task DownloadAsync(
        string cacheDirectory, bool localFilesOnly, IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
        => FetchAsync(cacheDirectory, localFilesOnly, progress, cancellationToken);

    /// <summary>The repositories the pair is downloaded from.</summary>
    internal static IReadOnlyList<string> Repositories => [SegmentationRepo, EmbeddingRepo];

    private static async Task<(string Segmentation, string Embedding)> FetchAsync(
        string cacheDirectory, bool localFilesOnly, IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
    {
        using var downloader = new HuggingFaceDownloader(cacheDirectory, localFilesOnly: localFilesOnly);
        var segDir = await downloader.DownloadModelAsync(
            SegmentationRepo, [SegmentationFile], progress: progress, cancellationToken: cancellationToken);
        var embDir = await downloader.DownloadModelAsync(
            EmbeddingRepo, [EmbeddingFile], progress: progress, cancellationToken: cancellationToken);
        return (segDir, embDir);
    }

    private SpeakerDiarizer(InferenceSession segmentation, InferenceSession embedding, int parallelRuns)
    {
        _parallelRuns = parallelRuns;
        _segmentation = segmentation;
        _embedding = embedding;
    }

    /// <summary>Bytes the pair takes on disk, as the repositories list them (2026-09-27).</summary>
    internal const long DownloadSizeBytes = 5_992_913 + 26_530_550;

    public static async Task<SpeakerDiarizer> LoadAsync(
        LMSupplyOptionsBase options, bool localFilesOnly,
        IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
    {
        var (parallelRuns, threadsPerRun) = Plan(options.Provider, options.ThreadCount, Environment.ProcessorCount);
        var (segDir, embDir) = await FetchAsync(options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory(), localFilesOnly, progress, cancellationToken);

        var segmentation = await OnnxSessionFactory.CreateWithInfoAsync(
            Path.Combine(segDir, SegmentationFile), options.Provider, Configure, progress, cancellationToken);
        try
        {
            var embedding = await OnnxSessionFactory.CreateWithInfoAsync(
                Path.Combine(embDir, EmbeddingFile), options.Provider, Configure, progress, cancellationToken);

            // An accelerator runs one window at a time; it has the parallelism inside.
            var onCpu = !segmentation.IsGpuActive && !embedding.IsGpuActive;
            return new SpeakerDiarizer(segmentation.Session, embedding.Session, onCpu ? parallelRuns : 1);
        }
        catch
        {
            segmentation.Session.Dispose();
            throw;
        }

        void Configure(SessionOptions session)
        {
            session.ApplyCommonOptions(options.LogLevel, threadsPerRun);
            // The arena keeps what every parallel run ever needed, about twice the memory, and is no faster here.
            session.EnableCpuMemArena = false;
        }
    }

    /// <summary>
    /// How many windows run at once on the CPU, and with how many threads each. Both models are small: ONNX Runtime's
    /// default pool (a thread per physical core) spends most of its time waiting on itself, so a run gets one thread and
    /// the cores go to the windows, which do not depend on each other. <paramref name="threadCount"/> is then the number
    /// of windows; without it, half the logical processors, at most 16, because each
    /// run holds about 10 MB. An accelerator asked for by name runs one window at a time, and threads serve what it leaves to the CPU.
    /// </summary>
    internal static (int ParallelRuns, int ThreadsPerRun) Plan(ExecutionProvider provider, int? threadCount, int processorCount)
    {
        if (threadCount < 1)
            throw new ArgumentOutOfRangeException(nameof(threadCount), threadCount, "ThreadCount must be at least 1, or null for the default.");

        return provider is ExecutionProvider.Cpu or ExecutionProvider.Auto
            ? (threadCount ?? Math.Clamp(processorCount / 2, 1, 16), 1)
            : (1, threadCount ?? Math.Clamp(processorCount / 2, 1, 4));
    }

    /// <summary>
    /// Runs <paramref name="body"/> for 0 … <paramref name="count"/> − 1, at most <paramref name="degree"/> at once. A failure
    /// comes out as itself, as it would from a plain loop, not inside an <see cref="AggregateException"/>.
    /// </summary>
    internal static void ForEach(int count, int degree, Action<int> body, CancellationToken cancellationToken)
    {
        try
        {
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = degree, CancellationToken = cancellationToken }, body);
        }
        catch (AggregateException ex)
        {
            ExceptionDispatchInfo.Capture(ex.Flatten().InnerExceptions[0]).Throw();
        }
    }

    /// <summary>Speaker turns of 16 kHz mono <paramref name="samples"/>, ordered by start.</summary>
    public IReadOnlyList<DiarizedTurn> Diarize(float[] samples, int numSpeakers = 0, float threshold = DefaultThreshold,
        int minSpeakers = 0, int maxSpeakers = 0, CancellationToken cancellationToken = default)
    {
        if (samples.Length == 0)
            return [];

        // 1. Segmentation → per-window multi-label activity [frames, 3].
        var chunkStarts = ChunkStarts(samples.Length);
        var labels = new int[chunkStarts.Count][,];
        ForEach(labels.Length, _parallelRuns, c => labels[c] = Segment(samples, chunkStarts[c]), cancellationToken);

        var speakersPerFrame = SpeakersPerFrame(labels);
        if (speakersPerFrame.All(c => c == 0))
            return [];

        // 2. One embedding per (window, local speaker) with enough non-overlapped activity.
        var candidates = new List<(int Chunk, int Speaker, bool[] Active)>();
        for (var c = 0; c < labels.Length; c++)
        {
            var label = labels[c];
            var frames = label.GetLength(0);
            for (var s = 0; s < LocalSpeakers; s++)
            {
                var active = new bool[frames];
                var count = 0;
                for (var f = 0; f < frames; f++)
                {
                    var overlapped = label[f, 0] + label[f, 1] + label[f, 2] >= 2;
                    active[f] = label[f, s] == 1 && !overlapped;
                    if (active[f])
                        count++;
                }
                if (count >= MinActiveFrames)
                    candidates.Add((c, s, active));
            }
        }

        var embedded = new float[candidates.Count][];
        ForEach(embedded.Length, _parallelRuns, i =>
        {
            var (chunk, _, active) = candidates[i];
            embedded[i] = Embed(SpeakerAudio(samples, chunkStarts[chunk], active, active.Length));
        }, cancellationToken);

        // Kept in window order, whichever finished first: the clustering depends on it.
        var pairs = new List<(int Chunk, int Speaker)>();
        var embeddings = new List<float[]>();
        for (var i = 0; i < embedded.Length; i++)
        {
            if (embedded[i].Any(float.IsNaN))
                continue;
            pairs.Add((candidates[i].Chunk, candidates[i].Speaker));
            embeddings.Add(embedded[i]);
        }

        if (embeddings.Count == 0)
            return [];

        // 3. Cluster embeddings into global speakers.
        var dim = embeddings[0].Length;
        var flat = new float[embeddings.Count * dim];
        for (var i = 0; i < embeddings.Count; i++)
            embeddings[i].CopyTo(flat, i * dim);
        var clusters = AgglomerativeClustering.Cluster(flat, dim, threshold, numSpeakers, minSpeakers, maxSpeakers);
        var globalSpeakers = clusters.Max() + 1;
        var map = new Dictionary<(int, int), int>();
        for (var i = 0; i < pairs.Count; i++)
            map[pairs[i]] = clusters[i];

        // 4. Aggregate relabelled windows into a global frame × speaker count; keep the top-k per frame.
        var totalFrames = (WindowSize + (labels.Length - 1) * WindowShift) / ReceptiveFieldShift + 1;
        var counts = new int[totalFrames, globalSpeakers];
        for (var c = 0; c < labels.Length; c++)
        {
            var offset = (int)((float)c * WindowShift / ReceptiveFieldShift + 0.5f);
            var label = labels[c];
            for (var s = 0; s < LocalSpeakers; s++)
            {
                if (!map.TryGetValue((c, s), out var g))
                    continue;
                for (var f = 0; f < label.GetLength(0) && offset + f < totalFrames; f++)
                    counts[offset + f, g] += label[f, s];
            }
        }

        var usable = totalFrames;
        if (samples.Length < WindowSize || (samples.Length - WindowSize) % WindowShift > 0)
            usable = Math.Min(totalFrames, samples.Length / ReceptiveFieldShift + 1);

        var final = new int[usable, globalSpeakers];
        for (var f = 0; f < usable; f++)
        {
            var k = speakersPerFrame[Math.Min(f, speakersPerFrame.Length - 1)];
            if (k == 0)
                continue;
            foreach (var g in TopK(counts, f, globalSpeakers, k))
                final[f, g] = 1;
        }

        return ToTurns(final, globalSpeakers);
    }

    private static List<int> ChunkStarts(int n)
    {
        var starts = new List<int>();
        if (n <= WindowSize)
        {
            starts.Add(0);
            return starts;
        }
        var full = (n - WindowSize) / WindowShift + 1;
        for (var i = 0; i < full; i++)
            starts.Add(i * WindowShift);
        if ((n - WindowSize) % WindowShift > 0)
            starts.Add(full * WindowShift);
        return starts;
    }

    private int[,] Segment(float[] samples, int start)
    {
        var buffer = new float[WindowSize];
        var length = Math.Min(WindowSize, samples.Length - start);
        Array.Copy(samples, start, buffer, 0, length);

        var input = new DenseTensor<float>(buffer, [1, 1, WindowSize]);
        using var results = _segmentation.Run([NamedOnnxValue.CreateFromTensor(_segmentation.InputMetadata.Keys.First(), input)]);
        var output = results[0].AsTensor<float>();
        var frames = output.Dimensions[1];
        var classes = output.Dimensions[2];

        var label = new int[frames, LocalSpeakers];
        for (var f = 0; f < frames; f++)
        {
            var best = 0;
            for (var k = 1; k < classes; k++)
                if (output[0, f, k] > output[0, f, best])
                    best = k;
            foreach (var s in s_powerset[best])
                label[f, s] = 1;
        }
        return label;
    }

    private static int[] SpeakersPerFrame(int[][,] labels)
    {
        var totalFrames = (WindowSize + (labels.Length - 1) * WindowShift) / ReceptiveFieldShift + 1;
        var count = new float[totalFrames];
        var weight = new float[totalFrames];
        for (var c = 0; c < labels.Length; c++)
        {
            var offset = (int)((float)c * WindowShift / ReceptiveFieldShift + 0.5f);
            var label = labels[c];
            for (var f = 0; f < label.GetLength(0) && offset + f < totalFrames; f++)
            {
                count[offset + f] += label[f, 0] + label[f, 1] + label[f, 2];
                weight[offset + f] += 1;
            }
        }
        var result = new int[totalFrames];
        for (var f = 0; f < totalFrames; f++)
            result[f] = (int)(count[f] / (weight[f] + 1e-12f) + 0.5f);
        return result;
    }

    private static float[] SpeakerAudio(float[] samples, int chunkStart, bool[] active, int frames)
    {
        var parts = new List<float>();
        var f = 0;
        while (f < frames)
        {
            if (!active[f])
            {
                f++;
                continue;
            }
            var begin = f;
            while (f < frames && active[f])
                f++;
            var end = f < frames ? f : frames - 1;
            var from = chunkStart + (int)((float)begin / frames * WindowSize);
            var to = Math.Min(samples.Length, chunkStart + (int)((float)end / frames * WindowSize));
            for (var i = from; i < to; i++)
                parts.Add(samples[i]);
        }
        return parts.ToArray();
    }

    private float[] Embed(float[] audio)
    {
        var features = _fbank.Compute(audio);
        var frames = features.Length / _fbank.NumBins;
        if (frames == 0)
            return [float.NaN];
        var input = new DenseTensor<float>(features, [1, frames, _fbank.NumBins]);
        using var results = _embedding.Run([NamedOnnxValue.CreateFromTensor(_embedding.InputMetadata.Keys.First(), input)]);
        return results[0].AsTensor<float>().ToArray();
    }

    private static IEnumerable<int> TopK(int[,] counts, int frame, int speakers, int k)
    {
        var order = Enumerable.Range(0, speakers).OrderByDescending(g => counts[frame, g]).ThenBy(g => g);
        return order.Take(k);
    }

    /// <summary>Frame labels → turns: frame times, merging same-speaker gaps below 0.5 s, dropping turns under 0.3 s.</summary>
    internal static IReadOnlyList<DiarizedTurn> ToTurns(int[,] labels, int speakerCount)
    {
        const double scale = (double)ReceptiveFieldShift / SampleRate;
        const double offset = 0.5 * ReceptiveFieldSize / SampleRate;
        var frames = labels.GetLength(0);
        var turns = new List<DiarizedTurn>();

        for (var s = 0; s < Math.Min(speakerCount, labels.GetLength(1)); s++)
        {
            var own = new List<(double Start, double End)>();
            var activeStart = labels[0, s] > 0 ? 0 : -1;
            for (var f = 1; f < frames; f++)
            {
                if (activeStart >= 0 && labels[f, s] == 0)
                {
                    own.Add((activeStart * scale + offset, f * scale + offset));
                    activeStart = -1;
                }
                else if (activeStart < 0 && labels[f, s] == 1)
                {
                    activeStart = f;
                }
            }
            if (activeStart >= 0)
                own.Add((activeStart * scale + offset, (frames - 1) * scale + offset));

            for (var i = 0; i + 1 < own.Count;)
            {
                if (own[i + 1].Start - own[i].End < MinDurationOff)
                {
                    own[i] = (own[i].Start, own[i + 1].End);
                    own.RemoveAt(i + 1);
                }
                else
                {
                    i++;
                }
            }

            foreach (var (start, end) in own)
            {
                if (end - start <= MinDurationOn)
                    continue;
                turns.Add(new DiarizedTurn(start, end, s));
            }
        }

        // Number speakers by first appearance so labels read S1, S2, … in speaking order.
        turns.Sort((a, b) => a.Start.CompareTo(b.Start));
        var order = new Dictionary<int, int>();
        for (var i = 0; i < turns.Count; i++)
        {
            if (!order.TryGetValue(turns[i].Speaker, out var id))
                order[turns[i].Speaker] = id = order.Count;
            turns[i] = turns[i] with { Speaker = id };
        }
        return turns;
    }

    public ValueTask DisposeAsync()
    {
        _segmentation.Dispose();
        _embedding.Dispose();
        return ValueTask.CompletedTask;
    }
}
