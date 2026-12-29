using AwesomeAssertions;
using LMSupply.Reranker.Infrastructure;

namespace LMSupply.Reranker.Tests;

/// <summary>A model outside the catalog reads as much as its own files say, not an assumed 512 tokens.</summary>
public sealed class ModelLengthTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("lmsupply-rlen-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Theory]
    [InlineData("""{"model_type":"bert","max_position_embeddings":512}""", null, 512)]
    [InlineData("""{"model_type":"modernbert","max_position_embeddings":8192}""", null, 8192)]
    [InlineData("""{"model_type":"xlm-roberta","max_position_embeddings":8194,"pad_token_id":1}""", null, 8192)]
    [InlineData("""{"model_type":"xlm-roberta","max_position_embeddings":514}""", null, 512)]
    [InlineData("""{"model_type":"bert","max_position_embeddings":2048}""", """{"model_max_length":1024}""", 1024)]
    [InlineData("""{"model_type":"bert","max_position_embeddings":512}""", """{"model_max_length":1000000000000000019884624838656}""", 512)]
    [InlineData(null, """{"model_max_length":4096}""", 4096)]
    [InlineData("""{"model_type":"bert"}""", null, null)]
    [InlineData("""{"max_position_embeddings":"many"}""", "not json", null)]
    [InlineData("[1]", null, null)]
    [InlineData(null, null, null)]
    public void Read_TakesTheSmallerOfWhatTheFilesSay(string? config, string? tokenizerConfig, int? expected)
    {
        if (config is not null)
            File.WriteAllText(Path.Combine(_dir, "config.json"), config);
        if (tokenizerConfig is not null)
            File.WriteAllText(Path.Combine(_dir, "tokenizer_config.json"), tokenizerConfig);

        ModelLength.Read(_dir).Should().Be(expected);
    }
}
