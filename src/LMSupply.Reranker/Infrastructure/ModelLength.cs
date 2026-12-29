using System.Text.Json;

namespace LMSupply.Reranker.Infrastructure;

/// <summary>How many tokens a model reads at once, as the files published with it say.</summary>
internal static class ModelLength
{
    // RoBERTa's position table starts after the padding index, so its last positions are not usable: a table of 514 reads 512.
    private static readonly HashSet<string> PositionsAfterPadding =
        new(StringComparer.OrdinalIgnoreCase) { "roberta", "xlm-roberta", "xlm-roberta-xl", "camembert" };

    /// <summary>
    /// The smaller of the positions in <c>config.json</c> and the tokenizer's <c>model_max_length</c> in
    /// <c>tokenizer_config.json</c>, from <paramref name="directory"/>, or <see langword="null"/> when neither says.
    /// </summary>
    internal static int? Read(string directory)
    {
        int? length = null;
        if (Open(Path.Combine(directory, "config.json")) is { } config)
        {
            using (config)
            {
                length = Positive(config.RootElement, "max_position_embeddings");
                if (length is { } positions && config.RootElement.TryGetProperty("model_type", out var type)
                    && type.ValueKind == JsonValueKind.String && PositionsAfterPadding.Contains(type.GetString()!))
                {
                    var padding = Positive(config.RootElement, "pad_token_id") ?? 1;
                    length = positions - padding - 1 is > 0 and var usable ? usable : null;
                }
            }
        }

        if (Open(Path.Combine(directory, "tokenizer_config.json")) is { } tokenizer)
        {
            using (tokenizer)
            {
                // A tokenizer without a limit writes 1e30, which is no Int32.
                if (Positive(tokenizer.RootElement, "model_max_length") is { } limit && !(length <= limit))
                    length = limit;
            }
        }

        return length;
    }

    private static int? Positive(JsonElement root, string name) =>
        root.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out var number) && number > 0
            ? number
            : null;

    // A file that is missing or is not a JSON object says nothing about the length.
    private static JsonDocument? Open(string path)
    {
        if (!File.Exists(path))
            return null;

        try
        {
            var document = JsonDocument.Parse(File.ReadAllBytes(path));
            if (document.RootElement.ValueKind == JsonValueKind.Object)
                return document;
            document.Dispose();
        }
        catch (JsonException)
        {
        }

        return null;
    }
}
