using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using AwesomeAssertions;
using LMSupply.Exceptions;
using LMSupply.Llama.Server;
using LMSupply.Translator.Core;
using LMSupply.Translator.Models;

namespace LMSupply.Translator.Tests;

/// <summary>
/// The multilingual GGUF translator against a server that answers from a script: which languages a load ends up with, what
/// it sends, and what it makes of the answer. Network-free.
/// </summary>
public class LlamaServerTranslatorTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private sealed class ScriptedServer(string content, string finishReason = "stop") : HttpMessageHandler
    {
        public List<JsonNode> Requests { get; } = [];

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            request.RequestUri!.AbsolutePath.Should().Be("/v1/chat/completions");
            Requests.Add(JsonNode.Parse(await request.Content!.ReadAsStringAsync(cancellationToken))!);
            var json = new JsonObject
            {
                ["choices"] = new JsonArray(new JsonObject
                {
                    ["index"] = 0,
                    ["finish_reason"] = finishReason,
                    ["message"] = new JsonObject { ["role"] = "assistant", ["content"] = content }
                })
            }.ToJsonString();
            return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(json, Encoding.UTF8, "application/json") };
        }
    }

    private static TranslatorModelInfo Resolve(string model, TranslatorOptions? options = null) =>
        LocalTranslator.WithDirection(new TranslatorModelRegistry(TranslatorModels.All).Resolve(model), options ?? new TranslatorOptions());

    private static LlamaServerTranslatorModel Create(ScriptedServer server, string model = "en-ko", TranslatorOptions? options = null)
    {
        var client = new LlamaServerClient("http://fake", new HttpClient(server));
        options ??= new TranslatorOptions();
        return new LlamaServerTranslatorModel(Resolve(model, options), options, _ => ValueTask.FromResult(client), lease: null);
    }

    [Fact]
    public async Task ATranslation_IsAskedInThePublishersWords_Greedily_WithNoPenaltyAndNoThinking()
    {
        var server = new ScriptedServer(" 안녕하세요, 세계!\n");
        await using var translator = Create(server, options: new TranslatorOptions { MaxLength = 64 });

        var result = await translator.TranslateAsync("Hello, world!", Ct);

        var request = server.Requests.Should().ContainSingle().Which;
        request["messages"]![0]!["content"]!.GetValue<string>()
            .Should().Be("请将以下英语文本翻译为韩语，直接输出翻译结果，不要进行任何解释。\n\nHello, world!");
        request["max_tokens"]!.GetValue<int>().Should().Be(64);
        request["temperature"]!.GetValue<float>().Should().Be(0);
        (request["repeat_penalty"]?.GetValue<float>() ?? 1).Should().Be(1, "a text that repeats a word needs its translation to");
        request["chat_template_kwargs"]!["enable_thinking"]!.GetValue<bool>().Should().BeFalse();

        result.TranslatedText.Should().Be("안녕하세요, 세계!");
        (result.SourceLanguage, result.TargetLanguage).Should().Be(("en", "ko"));
        result.IsTruncated.Should().BeFalse();
    }

    [Fact]
    public async Task ATranslationCutAtMaxLength_SaysSo()
    {
        await using var translator = Create(new ScriptedServer("안녕", finishReason: "length"));

        (await translator.TranslateAsync("Hello, world!", Ct)).IsTruncated.Should().BeTrue();
    }

    [Fact]
    public async Task AMultilingualModel_TakesItsLanguagesFromTheOptions_AndNamesNoSourceItWasNotTold()
    {
        var server = new ScriptedServer("Guten Tag");
        await using var translator = Create(server, "index-translate-2b", new TranslatorOptions { TargetLanguage = "de-AT" });

        await translator.TranslateAsync("안녕하세요", Ct);

        translator.SourceLanguage.Should().Be("auto");
        server.Requests[0]["messages"]![0]!["content"]!.GetValue<string>().Should().StartWith("请将以下文本翻译为德语，");
    }

    [Fact]
    public void AMultilingualModel_WithNoTarget_IsRefused_AndTheMessageNamesTheOption()
    {
        var act = () => IndexTranslate.ThrowIfUnsupported(Resolve("index-translate-2b"));

        act.Should().Throw<ArgumentException>().WithMessage("*TargetLanguage*");
    }

    [Theory]
    [InlineData("xx")]
    [InlineData("zh-TW")] // a script the model has no word for is refused, not answered in the other one
    public void ALanguageTheModelIsNotAskedFor_IsRefused(string target)
    {
        var act = () => IndexTranslate.ThrowIfUnsupported(Resolve("index-translate-2b", new TranslatorOptions { TargetLanguage = target }));

        act.Should().Throw<ArgumentException>().WithMessage($"*'{target}'*Known codes: *ko*");
    }

    [Theory]
    [InlineData("ko-en", null, "ja")]
    [InlineData("ko-en", "ja", null)]
    [InlineData("en-ko", null, "ja")]
    public void AnOptionCannotTurnAModelOfOnePair_ToAnother(string model, string? source, string? target)
    {
        var act = () => Resolve(model, new TranslatorOptions { SourceLanguage = source, TargetLanguage = target });

        act.Should().Throw<ArgumentException>().WithMessage($"*'{model}'*index-translate-2b*");
    }

    [Fact]
    public void AnOptionThatAgreesWithTheModelsPair_IsAccepted()
    {
        var info = Resolve("ko-en", new TranslatorOptions { SourceLanguage = "KO", TargetLanguage = "en" });

        (info.SourceLanguage, info.TargetLanguage).Should().Be(("ko", "en"));
    }

    [Theory]
    [InlineData("IndexTeam/Index-Translate-9B-GGUF", true)]
    [InlineData("/models/Index-Translate-2B.Q8_0.gguf", true)]
    [InlineData("someone/Other-Instruct-GGUF", false)]
    public void AGgufModelByRepositoryOrPath_IsOfAKnownFamily_OrRefusedBeforeAnyDownload(string model, bool known)
    {
        var info = Resolve(model, new TranslatorOptions { TargetLanguage = "ko" });
        info.Format.Should().Be(TranslatorModelFormat.Gguf);

        var act = () => IndexTranslate.ThrowIfUnsupported(info);

        if (known)
            act.Should().NotThrow();
        else
            act.Should().Throw<NotSupportedException>().WithMessage("*someone/Other-Instruct-GGUF*LMSupply.Generator*");
    }

    [Fact]
    public async Task AMissingGgufFile_IsNotFound()
    {
        var act = () => LocalTranslator.LoadAsync(
            "/nowhere/Index-Translate-2B.Q4_K_M.gguf", new TranslatorOptions { TargetLanguage = "ko" }, cancellationToken: Ct);

        await act.Should().ThrowAsync<ModelNotFoundException>();
    }
}
