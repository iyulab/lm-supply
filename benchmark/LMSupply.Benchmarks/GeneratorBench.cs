using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Text;
using LMSupply.Generator;
using LMSupply.Generator.Models;
using LMSupply.Hardware;

namespace LMSupply.Benchmarks;

/// <summary>
/// Measures a GGUF model through <see cref="LocalGenerator"/> under several <see cref="LlamaOptions"/> variants, so a
/// change to a server option is judged on the launch LMSupply itself builds rather than on a hand-written copy of it.
/// </summary>
/// <remarks>
/// Not a BenchmarkDotNet suite: a variant starts one server, and the figures are the server's own timings over a set
/// of prompts, not the time a .NET method takes. Each variant gets the same prompts, all different from one another,
/// so an option that keeps state across requests (n-gram speculative decoding, the prompt cache) gains nothing from a
/// repeated prompt.
/// <code>
/// dotnet run -c Release -- generator --model &lt;path.gguf&gt;
///     [--variant name=Property:Value[,Property:Value...]]...   (default: auto, baseline)
///     [--prompts 12] [--max-tokens 256] [--context 8192] [--out results.csv]
/// </code>
/// <c>auto</c> loads with no <see cref="LlamaOptions"/> (what LMSupply picks for the host). Every other variant starts
/// from <c>baseline</c> — <c>LlamaOptions.GetOptimalForHardware(gpu, modelSize, layers)</c> for this model — and
/// sets the listed properties, e.g. <c>fa-off=FlashAttention:false</c>, <c>kv-f16=TypeK:F16,TypeV:F16</c>,
/// <c>ngram=SpeculativeDecoding:Ngram</c>, <c>batch2k=BatchSize:2048</c>.
/// </remarks>
public static class GeneratorBench
{
    private static readonly string[] Topics =
    [
        "how tides form", "the history of the printing press", "why bread rises", "how a bicycle stays upright",
        "the water cycle", "how vaccines train the immune system", "why the sky is blue", "how compilers work",
        "the life of a honeybee colony", "how glaciers shape valleys", "why cats purr", "how a refrigerator cools",
        "the invention of the telephone", "how volcanoes erupt", "why leaves change colour", "how bridges carry load",
        "the origins of chess", "how solar panels make electricity", "why we dream", "how coral reefs grow",
        "the first transatlantic flight", "how a camera lens focuses", "why ice floats", "how earthquakes are measured",
    ];

    private static readonly string[] Tasks =
    [
        "Explain {0} to a curious twelve-year-old in two paragraphs.",
        "Write a short encyclopedia entry about {0}.",
        "List five surprising facts about {0}, one sentence each.",
        "Describe {0} as if you were narrating a documentary.",
    ];

    public static async Task<int> RunAsync(string[] args)
    {
        string? model = null, output = null;
        int prompts = 12, maxTokens = 256, context = 8192;
        var variants = new List<(string Name, string Spec)>();

        for (var i = 0; i < args.Length; i++)
        {
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value.");
            switch (args[i])
            {
                case "--model": model = Next(); break;
                case "--out": output = Next(); break;
                case "--prompts": prompts = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--max-tokens": maxTokens = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--context": context = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--variant":
                    var spec = Next();
                    var eq = spec.IndexOf('=');
                    variants.Add(eq < 0 ? (spec, "") : (spec[..eq], spec[(eq + 1)..]));
                    break;
                default: throw new ArgumentException($"Unknown argument {args[i]}.");
            }
        }

        if (model is null)
        {
            Console.Error.WriteLine("generator: --model <path.gguf> is required.");
            return 2;
        }

        if (variants.Count == 0)
            variants.AddRange([("auto", ""), ("baseline", "")]);

        var baseline = await BaselineAsync(model);
        var promptSet = Prompts(prompts);

        var rows = new List<Row>();
        foreach (var (name, spec) in variants)
        {
            var llama = name == "auto" ? null : Apply(Clone(baseline), spec);
            rows.Add(await MeasureAsync(name, spec, model, llama, context, maxTokens, promptSet));
            Console.WriteLine(rows[^1].Format());
        }

        var csv = new StringBuilder(Row.Header).Append('\n');
        foreach (var row in rows)
            csv.Append(row.Csv()).Append('\n');
        if (output is not null)
            await File.WriteAllTextAsync(output, csv.ToString());

        return rows.All(r => r.Error is null) ? 0 : 1;
    }

    /// <summary>The first <paramref name="count"/> prompts, all different from one another.</summary>
    internal static string[] Prompts(int count)
    {
        var set = Enumerable.Range(0, count)
            .Select(k => string.Format(CultureInfo.InvariantCulture, Tasks[k % Tasks.Length], Topics[k % Topics.Length]))
            .ToArray();
        return set.Distinct().Count() == set.Length
            ? set
            : throw new ArgumentException($"--prompts {count} would repeat a prompt; at most {Topics.Length} are different.");
    }

    private static async Task<LlamaOptions> BaselineAsync(string model)
    {
        var metadata = await MemoryEstimator.ReadGgufMetadataAsync(model);
        return LlamaOptions.GetOptimalForHardware(
            HardwareProfile.Current.GpuInfo, new FileInfo(model).Length, metadata?.LayerCount ?? 32);
    }

    private static readonly PropertyInfo[] Settable = typeof(LlamaOptions)
        .GetProperties(BindingFlags.Public | BindingFlags.Instance)
        .Where(p => p.CanRead && p.CanWrite)
        .ToArray();

    internal static LlamaOptions Clone(LlamaOptions source)
    {
        var copy = new LlamaOptions();
        foreach (var p in Settable)
            p.SetValue(copy, p.GetValue(source));
        return copy;
    }

    /// <summary>Sets <c>Property:Value</c> pairs, comma-separated, on <paramref name="options"/>.</summary>
    internal static LlamaOptions Apply(LlamaOptions options, string spec)
    {
        foreach (var pair in spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var colon = pair.IndexOf(':');
            if (colon < 0)
                throw new ArgumentException($"'{pair}' is not Property:Value.");

            var name = pair[..colon];
            var text = pair[(colon + 1)..];
            var property = Settable.FirstOrDefault(p => p.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
                ?? throw new ArgumentException(
                    $"LlamaOptions has no settable property '{name}'. Known: {string.Join(", ", Settable.Select(p => p.Name))}.");

            var type = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
            object? value = text.Equals("null", StringComparison.OrdinalIgnoreCase) ? null
                : type.IsEnum ? Enum.Parse(type, text, ignoreCase: true)
                : type == typeof(TimeSpan) ? TimeSpan.Parse(text, CultureInfo.InvariantCulture)
                : type == typeof(IReadOnlyList<string>) ? text.Split(' ', StringSplitOptions.RemoveEmptyEntries)
                : Convert.ChangeType(text, type, CultureInfo.InvariantCulture);
            property.SetValue(options, value);
        }

        return options;
    }

    private static async Task<Row> MeasureAsync(
        string name, string spec, string model, LlamaOptions? llama, int context, int maxTokens, string[] prompts)
    {
        var before = ServerIds();
        var loadClock = Stopwatch.StartNew();
        try
        {
            await using var generator = await LocalGenerator.LoadAsync(
                model, new GeneratorOptions { LlamaOptions = llama, MaxContextLength = context });
            var loadSeconds = loadClock.Elapsed.TotalSeconds;
            var server = ServerIds().Except(before).Select(TryGetProcess).FirstOrDefault(p => p is not null);
            long peakRss = 0;

            void Sample()
            {
                if (server is null) return;
                server.Refresh();
                peakRss = Math.Max(peakRss, server.WorkingSet64);
            }

            var options = new GenerationOptions { MaxTokens = maxTokens, Temperature = 0f };
            await generator.GenerateChatWithUsageAsync([ChatMessage.User("Say hello.")], options); // warm-up
            Sample();

            var decode = new List<double>();
            var prefill = new List<double>();
            var promptMs = new List<double>();
            var completion = 0;
            foreach (var prompt in prompts)
            {
                var result = await generator.GenerateChatWithUsageAsync([ChatMessage.User(prompt)], options);
                Sample();
                completion += result.Usage.CompletionTokens;
                if (result.Timings?.CompletionTokensPerSecond is { } d) decode.Add(d);
                if (result.Timings?.PromptTokensPerSecond is { } p) prefill.Add(p);
                if (result.Timings?.PromptDuration is { } ms) promptMs.Add(ms.TotalMilliseconds);
            }

            return new Row(name, spec, loadSeconds, prompts.Length, completion,
                Median(decode), Median(prefill), Median(promptMs), peakRss / (1024.0 * 1024.0), null);
        }
        catch (Exception ex)
        {
            return new Row(name, spec, 0, 0, 0, null, null, null, null, ex.GetBaseException().Message);
        }
    }

    internal static HashSet<int> ServerIds()
        => Process.GetProcesses()
            .Where(p => { try { return p.ProcessName.StartsWith("llama-server", StringComparison.Ordinal); } catch { return false; } })
            .Select(p => p.Id)
            .ToHashSet();

    private static Process? TryGetProcess(int id)
    {
        try { return Process.GetProcessById(id); } catch { return null; }
    }

    internal static double? Median(List<double> values)
    {
        if (values.Count == 0) return null;
        values.Sort();
        var mid = values.Count / 2;
        return values.Count % 2 == 1 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
    }

    private sealed record Row(
        string Variant, string Spec, double LoadSeconds, int Requests, int CompletionTokens,
        double? DecodeTokensPerSecond, double? PrefillTokensPerSecond, double? PromptMilliseconds,
        double? ServerPeakRssMiB, string? Error)
    {
        // The rates and the prompt time are llama-server's own timings (medians over the requests). The memory is
        // the server process's peak resident set: it includes the model file's mapped pages, grows with the pages a run
        // touches, and on a GPU with its own memory does not count what the GPU holds.
        public const string Header =
            "variant,spec,load_s,requests,completion_tokens,decode_tok_s_median,prefill_tok_s_median,prompt_ms_median,server_peak_rss_mib,error";

        private static string F(double? v) => v?.ToString("0.0", CultureInfo.InvariantCulture) ?? "";

        public string Csv()
            => $"{Variant},\"{Spec}\",{F(LoadSeconds)},{Requests},{CompletionTokens},{F(DecodeTokensPerSecond)}," +
               $"{F(PrefillTokensPerSecond)},{F(PromptMilliseconds)},{F(ServerPeakRssMiB)},\"{Error?.Replace('"', '\'')}\"";

        public string Format()
            => Error is not null
                ? $"{Variant,-12} failed: {Error}"
                : $"{Variant,-12} decode {F(DecodeTokensPerSecond),7} tok/s · prefill {F(PrefillTokensPerSecond),8} tok/s · " +
                  $"prompt {F(PromptMilliseconds),7} ms · rss {F(ServerPeakRssMiB),7} MiB · load {F(LoadSeconds)} s";
    }
}
