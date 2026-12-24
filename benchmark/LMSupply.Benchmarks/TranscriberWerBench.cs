using System.Diagnostics;
using System.Globalization;
using LMSupply.Transcriber;

namespace LMSupply.Benchmarks;

/// <summary>
/// Transcribes a set of recordings with a known transcript through <see cref="LocalTranscriber"/>, so the word error rate
/// is that of the file a load picks and of this package's decoding, not of the original weights.
/// </summary>
/// <remarks>
/// Not a BenchmarkDotNet suite: the figure is the error rate, and the speed is audio seconds per second over the whole set.
/// <code>
/// dotnet run -c Release -- transcriber-wer --manifest &lt;list.tsv&gt; --out &lt;dir&gt;
///     [--model alias[:quantization]]...   (default: default)
///     [--language en] [--provider cpu] [--threads 4]
/// </code>
/// The manifest has one recording per line: audio path (relative to the manifest), a tab, the transcript. Each model
/// writes <c>&lt;model&gt;.tsv</c> with the reference and what was heard; <c>benchmark/score_wer.py</c> scores those files.
/// </remarks>
public static class TranscriberWerBench
{
    public static async Task<int> RunAsync(string[] args)
    {
        string? manifest = null, output = null, language = null;
        var provider = ExecutionProvider.Auto;
        int? threads = null;
        var models = new List<string>();

        for (var i = 0; i < args.Length; i++)
        {
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value.");
            switch (args[i])
            {
                case "--manifest": manifest = Next(); break;
                case "--out": output = Next(); break;
                case "--model": models.Add(Next()); break;
                case "--language": language = Next(); break;
                case "--provider": provider = Enum.Parse<ExecutionProvider>(Next(), ignoreCase: true); break;
                case "--threads": threads = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                default: throw new ArgumentException($"Unknown argument '{args[i]}'.");
            }
        }

        if (manifest is null || output is null)
        {
            Console.Error.WriteLine("transcriber-wer needs --manifest <list.tsv> and --out <dir>.");
            return 2;
        }

        if (models.Count == 0)
            models.Add("default");

        var root = Path.GetDirectoryName(Path.GetFullPath(manifest))!;
        var recordings = (await File.ReadAllLinesAsync(manifest))
            .Where(line => line.Length > 0)
            .Select(line => line.Split('\t', 2))
            .Select(parts => (Audio: Path.Combine(root, parts[0]), Reference: parts[1]))
            .ToList();
        Directory.CreateDirectory(output);

        foreach (var name in models)
        {
            await using var model = await LocalTranscriber.LoadAsync(name, new TranscriberOptions { Provider = provider, ThreadCount = threads });
            await model.WarmupAsync();

            // Written as it goes: a long run can be read, and a stopped one keeps what it measured.
            await using var rows = new StreamWriter(Path.Combine(output, name.Replace(':', '-') + ".tsv")) { AutoFlush = true };
            await rows.WriteAsync("file\taudio_seconds\tseconds\treference\theard\n");
            double audio = 0, elapsed = 0;
            foreach (var (path, reference) in recordings)
            {
                var watch = Stopwatch.StartNew();
                var result = await model.TranscribeAsync(path, new TranscribeOptions { Language = language });
                watch.Stop();

                var seconds = result.DurationSeconds ?? 0;
                audio += seconds;
                elapsed += watch.Elapsed.TotalSeconds;
                await rows.WriteAsync(string.Create(CultureInfo.InvariantCulture,
                    $"{Path.GetFileName(path)}\t{seconds:F2}\t{watch.Elapsed.TotalSeconds:F3}\t{reference}\t{OneLine(result.Text)}\n"));
            }

            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{name}: {recordings.Count} recordings, {audio / 60:F1} min of audio, {audio / elapsed:F1}x real time on {string.Join(", ", model.ActiveProviders)}"));
        }

        return 0;
    }

    private static string OneLine(string text) => text.ReplaceLineEndings(" ").Replace('\t', ' ').Trim();
}
