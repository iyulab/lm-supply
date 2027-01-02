using System.Text.Json;
using LMSupply.Exceptions;
using LMSupply.Synthesizer.Models;

namespace LMSupply.Synthesizer.Core.Supertonic;

/// <summary>The layout of a Supertonic model's repository, and the readers of its JSON files.</summary>
internal static class SupertonicFiles
{
    public const string Architecture = "Supertonic";

    public const string DurationPredictor = "onnx/duration_predictor.onnx";
    public const string TextEncoder = "onnx/text_encoder.onnx";
    public const string VectorEstimator = "onnx/vector_estimator.onnx";
    public const string Vocoder = "onnx/vocoder.onnx";
    public const string Config = "onnx/tts.json";
    public const string CharacterIds = "onnx/unicode_indexer.json";

    /// <summary>The speakers in the order of their ids: five female voices, five male ones.</summary>
    public static readonly string[] Speakers = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"];

    public static string Style(string speaker) => $"voice_styles/{speaker}.json";

    public static string[] All { get; } =
        [DurationPredictor, TextEncoder, VectorEstimator, Vocoder, Config, CharacterIds, .. Speakers.Select(Style)];

    public static bool Is(SynthesizerModelInfo model) =>
        string.Equals(model.Architecture, Architecture, StringComparison.OrdinalIgnoreCase);

    public static bool IsModelDirectory(string path) => File.Exists(Path.Combine(path, VectorEstimator));

    /// <summary>How a model's latent is laid out: <see cref="Channels"/> values for every <see cref="SamplesPerStep"/> samples.</summary>
    public sealed record Layout(int SampleRate, int SamplesPerStep, int Channels);

    public static Layout ReadLayout(string directory, string modelId) => Read(directory, Config, modelId, root =>
    {
        var audio = root.GetProperty("ae");
        var latent = root.GetProperty("ttl");
        var compress = latent.GetProperty("chunk_compress_factor").GetInt32();
        return new Layout(
            audio.GetProperty("sample_rate").GetInt32(),
            audio.GetProperty("base_chunk_size").GetInt32() * compress,
            latent.GetProperty("latent_dim").GetInt32() * compress);
    });

    public static int[] ReadCharacterIds(string directory, string modelId) =>
        Read(directory, CharacterIds, modelId, root => root.EnumerateArray().Select(e => e.GetInt32()).ToArray());

    /// <summary>A speaker's style: what the text encoder and the estimator take, and what the duration predictor takes.</summary>
    public sealed record SpeakerStyle(Tensor Voice, Tensor Duration);

    public sealed record Tensor(float[] Values, int[] Dimensions);

    public static SpeakerStyle ReadStyle(string directory, string speaker, string modelId) => Read(directory, Style(speaker), modelId,
        root => new SpeakerStyle(ReadTensor(root.GetProperty("style_ttl")), ReadTensor(root.GetProperty("style_dp"))));

    private static Tensor ReadTensor(JsonElement element)
    {
        var dimensions = element.GetProperty("dims").EnumerateArray().Select(d => d.GetInt32()).ToArray();
        var values = new List<float>(dimensions.Aggregate(1, (a, b) => a * b));
        Flatten(element.GetProperty("data"), values);
        return values.Count == values.Capacity
            ? new Tensor([.. values], dimensions)
            : throw new InvalidOperationException($"{values.Count} values for a shape of [{string.Join(", ", dimensions)}]");
    }

    private static void Flatten(JsonElement element, List<float> values)
    {
        if (element.ValueKind != JsonValueKind.Array)
        {
            values.Add(element.GetSingle());
            return;
        }

        foreach (var item in element.EnumerateArray())
            Flatten(item, values);
    }

    private static T Read<T>(string directory, string file, string modelId, Func<JsonElement, T> read)
    {
        var path = Path.Combine(directory, file);
        if (!File.Exists(path))
            throw new FileNotFoundException($"Model file not found: {path}", path);

        try
        {
            using var document = JsonDocument.Parse(File.ReadAllBytes(path));
            return read(document.RootElement);
        }
        catch (Exception ex) when (ex is JsonException or KeyNotFoundException or InvalidOperationException or FormatException)
        {
            throw new ModelLoadException($"'{file}' is not what a Supertonic model has there: {ex.Message}", modelId, ex);
        }
    }
}
