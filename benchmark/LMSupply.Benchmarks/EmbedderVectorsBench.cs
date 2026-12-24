using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using LMSupply.Embedder;

namespace LMSupply.Benchmarks;

/// <summary>
/// Writes the vectors <see cref="LocalEmbedder"/> gives for a retrieval test's queries and passages, so
/// <c>compare_embedder.py</c> can hold them against the original model's: whether the file a load picks, the tokenizer,
/// the pooling and the prefixes of this package keep the quality the model was published with.
/// </summary>
/// <remarks>
/// Not a BenchmarkDotNet suite.
/// <code>
/// dotnet run -c Release -- embedder-vectors --data &lt;dir&gt; --out &lt;dir&gt; --model entry --model default
///     [--provider auto|cpu|cuda|coreml] [--batch 32]
/// </code>
/// <c>--data</c> holds <c>queries.jsonl</c> and <c>passages.jsonl</c>, one <c>{"id": …, "text": …}</c> per line. Each
/// model writes <c>&lt;model&gt;.queries.f32</c> and <c>&lt;model&gt;.passages.f32</c>: the vectors one after another,
/// little-endian 32-bit floats, in the order of the input.
/// </remarks>
public static class EmbedderVectorsBench
{
    public static async Task<int> RunAsync(string[] args)
    {
        string? data = null, output = null;
        var models = new List<string>();
        var provider = ExecutionProvider.Auto;
        var batch = 32;
        for (var i = 0; i < args.Length; i++)
        {
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value.");
            switch (args[i])
            {
                case "--data": data = Next(); break;
                case "--out": output = Next(); break;
                case "--model": models.Add(Next()); break;
                case "--provider": provider = Enum.Parse<ExecutionProvider>(Next(), ignoreCase: true); break;
                case "--batch": batch = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                default: throw new ArgumentException($"Unknown argument {args[i]}.");
            }
        }

        if (data is null || output is null || models.Count == 0)
        {
            Console.Error.WriteLine("embedder-vectors: --data <dir>, --out <dir> and at least one --model are required.");
            return 2;
        }

        Directory.CreateDirectory(output);
        var queries = Texts(Path.Combine(data, "queries.jsonl"));
        var passages = Texts(Path.Combine(data, "passages.jsonl"));
        foreach (var name in models)
        {
            await using var model = await LocalEmbedder.LoadAsync(name, new EmbedderOptions { Provider = provider });
            var info = model.GetModelInfo();
            Console.WriteLine($"{name}: {info?.RepoId} on {string.Join(", ", model.ActiveProviders)}");
            var file = Path.Combine(output, name.Replace(':', '-').Replace('/', '-'));
            await WriteAsync($"{file}.queries.f32", queries, batch, b => model.EmbedQueryAsync(b));
            await WriteAsync($"{file}.passages.f32", passages, batch, b => model.EmbedPassageAsync(b));
        }

        return 0;
    }

    private static List<string> Texts(string path)
        => [.. File.ReadLines(path).Where(l => l.Length > 0).Select(l => JsonElement.Parse(l).GetProperty("text").GetString()!)];

    private static async Task WriteAsync(string path, List<string> texts, int batch, Func<IReadOnlyList<string>, ValueTask<float[][]>> embed)
    {
        // Texts of like length share a batch, so padding does not dominate the run; the file keeps the input's order.
        var order = Enumerable.Range(0, texts.Count).OrderBy(i => texts[i].Length).ToArray();
        var vectors = new float[texts.Count][];
        var clock = Stopwatch.StartNew();
        foreach (var chunk in order.Chunk(batch))
        {
            var result = await embed([.. chunk.Select(i => texts[i])]);
            for (var k = 0; k < chunk.Length; k++)
                vectors[chunk[k]] = result[k];
        }

        await using var file = File.Create(path);
        foreach (var vector in vectors)
            file.Write(MemoryMarshal.AsBytes<float>(vector));
        Console.WriteLine($"  {Path.GetFileName(path)}: {texts.Count} texts, {clock.Elapsed.TotalSeconds:F0} s");
    }
}
