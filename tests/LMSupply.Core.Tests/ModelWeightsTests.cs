using System.Security.Cryptography;
using System.Text;
using AwesomeAssertions;
using LMSupply.Core.Download;
using LMSupply.Download;

namespace LMSupply.Core.Tests;

/// <summary>Which files hold a model's weights, and a fingerprint that moves with the content of any of them.</summary>
public sealed class ModelWeightsTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("lmsupply-weights-").FullName;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    // A protobuf length-delimited field.
    private static byte[] Field(int number, params byte[][] parts)
    {
        var body = parts.SelectMany(p => p).ToArray();
        return [.. Varint((ulong)(number << 3 | 2)), .. Varint((ulong)body.Length), .. body];
    }

    private static byte[] Varint(ulong value)
    {
        var bytes = new List<byte>();
        for (; value > 0x7F; value >>= 7)
            bytes.Add((byte)(value & 0x7F | 0x80));
        bytes.Add((byte)value);
        return [.. bytes];
    }

    private static byte[] Text(string text) => Encoding.UTF8.GetBytes(text);

    private static byte[] ExternalTensor(string location) =>
        [.. Field(8, Text("w")), .. Field(13, Field(1, Text("location")), Field(2, Text(location))), .. Field(13, Field(1, Text("offset")), Field(2, Text("0")))];

    private string Write(string name, byte[] content)
    {
        var path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, content);
        return path;
    }

    private static string Sha256(byte[] content) => Convert.ToHexStringLower(SHA256.HashData(content));

    [Fact]
    public async Task One_file_is_its_own_SHA256()
    {
        var gguf = Write("m.gguf", Text("weights"));

        (await ModelWeights.Of(gguf).FingerprintAsync(Ct)).Should().Be(Sha256(Text("weights")));
    }

    [Fact]
    public void Every_file_an_ONNX_graph_names_is_found_wherever_the_tensor_sits()
    {
        // ir_version (varint), an initializer, a node attribute's tensor, a subgraph's initializer, a function's node.
        byte[] model =
        [
            0x08, 0x0A,
            .. Field(7,
                Field(5, ExternalTensor("model.onnx_data")),
                Field(5, Field(9, new byte[300])), // weights inside the graph: skipped
                Field(1, Field(5, Field(5, ExternalTensor("constant.bin")))),
                Field(1, Field(5, Field(6, Field(5, ExternalTensor("branch.bin")))))),
            .. Field(25, Field(7, Field(5, Field(5, ExternalTensor("function.bin"))))),
        ];
        foreach (var name in (string[])["model.onnx_data", "constant.bin", "branch.bin", "function.bin", "unrelated.bin"])
            Write(name, [1]);

        ModelWeights.Of(Write("model.onnx", model)).Files.Select(Path.GetFileName)
            .Should().Equal("model.onnx", "branch.bin", "constant.bin", "function.bin", "model.onnx_data");
    }

    [Fact]
    public async Task One_changed_byte_in_an_external_file_moves_the_fingerprint()
    {
        var model = Write("model.onnx", Field(7, Field(5, ExternalTensor("other-name.bin"))));
        Write("other-name.bin", [1, 2, 3]);
        var before = await ModelWeights.Of(model).FingerprintAsync(Ct);

        Write("other-name.bin", [1, 2, 4]);

        (await ModelWeights.Of(model).FingerprintAsync(Ct)).Should().NotBe(before);
    }

    [Fact]
    public async Task A_file_replaced_after_the_load_is_refused_not_reported_as_what_was_loaded()
    {
        var gguf = Write("m.gguf", Text("weights"));
        var loaded = ModelWeights.Of(gguf);

        Write("m.gguf", Text("another model"));

        await FluentActions.Awaiting(() => loaded.FingerprintAsync(Ct)).Should().ThrowAsync<InvalidOperationException>();
    }

    [Fact]
    public void Every_part_of_a_split_GGUF_is_counted()
    {
        var first = Write("m-00001-of-00002.gguf", [1]);
        var second = Write("m-00002-of-00002.gguf", [2]);

        ModelWeights.Of(first).Files.Should().Equal(first, second);
    }

    [Fact]
    public async Task A_hub_blob_that_was_verified_is_answered_from_its_name()
    {
        var name = new string('a', 64); // not the content's digest, which is how the test knows it was not read
        Directory.CreateDirectory(Path.Combine(_dir, "blobs"));
        var blob = Write(Path.Combine("blobs", name), Text("weights"));
        VerifiedBlobs.Add(blob);

        (await ModelWeights.Of(blob).FingerprintAsync(Ct)).Should().Be(name);
    }

    [Fact]
    public async Task A_hub_blob_nothing_verified_is_read_once_and_then_answered_from_its_name()
    {
        var content = Text("weights");
        var name = Convert.ToHexStringLower(SHA256.HashData(content));
        Directory.CreateDirectory(Path.Combine(_dir, "blobs"));
        var blob = Write(Path.Combine("blobs", name), content);
        VerifiedBlobs.Contains(blob).Should().BeFalse();

        (await ModelWeights.Of(blob).FingerprintAsync(Ct)).Should().Be(name);

        VerifiedBlobs.Contains(blob).Should().BeTrue();
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)] // replaced after it was verified
    public async Task A_hub_blob_whose_content_is_not_its_name_is_answered_by_its_content(bool verifiedBefore)
    {
        var original = Text("weights");
        var name = Convert.ToHexStringLower(SHA256.HashData(original));
        Directory.CreateDirectory(Path.Combine(_dir, "blobs"));
        var blob = Write(Path.Combine("blobs", name), original);
        if (verifiedBefore)
            VerifiedBlobs.Add(blob);
        var other = Text("weighTs");
        File.WriteAllBytes(blob, other);
        File.SetLastWriteTimeUtc(blob, DateTime.UtcNow.AddMinutes(1));

        (await ModelWeights.Of(blob).FingerprintAsync(Ct)).Should().Be(Convert.ToHexStringLower(SHA256.HashData(other)));
        VerifiedBlobs.Contains(blob).Should().BeFalse();
    }

    [Theory]
    [InlineData(new byte[] { 0x00 })]
    [InlineData(new byte[] { 0x3A, 0x7F, 0x00 })] // a graph longer than the file
    [InlineData(new byte[] { 0x08 })] // ends inside a value
    public void A_file_that_is_not_an_ONNX_model_is_refused(byte[] content) =>
        FluentActions.Invoking(() => ModelWeights.Of(Write("model.onnx", content))).Should().Throw<InvalidDataException>();

    [Fact]
    public void A_missing_external_file_is_refused() =>
        FluentActions.Invoking(() => ModelWeights.Of(Write("model.onnx", Field(7, Field(5, ExternalTensor("gone.bin"))))))
            .Should().Throw<FileNotFoundException>();
}
