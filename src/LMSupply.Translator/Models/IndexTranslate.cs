namespace LMSupply.Translator.Models;

/// <summary>
/// How an Index-Translate model is asked for a translation: the prompt and the language names of its publisher's own client
/// (github.com/bilibili/Index-Translate, <c>inference/llm/translate.py</c>). The model is trained on these Chinese words.
/// </summary>
internal static class IndexTranslate
{
    internal const string Architecture = "Index-Translate";

    /// <summary>The context a load asks for: the text and its translation together, in tokens.</summary>
    internal const int ContextSize = 8192;

    // The publisher's codes are ISO 639-1 where one exists and NLLB-style elsewhere (ukr_cyrl); only the first kind is a code a
    // .NET caller has at hand, so those languages are listed under their ISO 639-1 code.
    private static readonly Dictionary<string, string> Names = new(StringComparer.OrdinalIgnoreCase)
    {
        ["en"] = "英语", ["zh"] = "中文", ["de"] = "德语", ["fr"] = "法语", ["es"] = "西班牙语", ["ja"] = "日语", ["ko"] = "韩语",
        ["pt"] = "葡萄牙语", ["ru"] = "俄语", ["ar"] = "阿拉伯语", ["it"] = "意大利语", ["nl"] = "荷兰语", ["pl"] = "波兰语",
        ["ro"] = "罗马尼亚语", ["sv"] = "瑞典语", ["tr"] = "土耳其语", ["hi"] = "印地语", ["vi"] = "越南语", ["th"] = "泰语",
        ["id"] = "印尼语", ["ms"] = "马来语", ["fil"] = "菲律宾语", ["uk"] = "乌克兰语", ["fa"] = "波斯语", ["cs"] = "捷克语",
        ["el"] = "希腊语", ["da"] = "丹麦语", ["hu"] = "匈牙利语", ["fi"] = "芬兰语", ["nb"] = "书面挪威语", ["sk"] = "斯洛伐克语",
        ["bg"] = "保加利亚语",
    };

    /// <summary>
    /// The user message that asks for <paramref name="text"/> in <paramref name="target"/>; <paramref name="source"/> is named
    /// only when known.
    /// </summary>
    internal static string Prompt(string text, string source, string target)
    {
        var from = source == "auto" ? "" : NameOf(source, nameof(TranslatorOptions.SourceLanguage));
        return $"请将以下{from}文本翻译为{NameOf(target, nameof(TranslatorOptions.TargetLanguage))}，直接输出翻译结果，不要进行任何解释。\n\n{text.Trim()}";
    }

    /// <summary>Throws when the model cannot be asked for this pair.</summary>
    internal static void ThrowIfUnsupported(TranslatorModelInfo info)
    {
        if (info.Architecture != Architecture)
        {
            throw new NotSupportedException(
                $"'{info.Id}' is a GGUF model LMSupply.Translator has no translation prompt for; it knows Index-Translate. " +
                "Ask another instruct model for a translation with LMSupply.Generator.");
        }

        if (info.TargetLanguage == "auto")
        {
            throw new ArgumentException(
                $"'{info.AliasName}' translates into many languages: set {nameof(TranslatorOptions)}.{nameof(TranslatorOptions.TargetLanguage)}, " +
                "for example \"ko\".");
        }

        NameOf(info.TargetLanguage, nameof(TranslatorOptions.TargetLanguage));
        if (info.SourceLanguage != "auto")
            NameOf(info.SourceLanguage, nameof(TranslatorOptions.SourceLanguage));
    }

    // A region is dropped (en-US is English), except of Chinese, where it can name a script the model has no word for.
    private static string NameOf(string code, string option)
    {
        var primary = code.Split('-', '_')[0];
        if (Names.TryGetValue(code, out var name) ||
            (!primary.Equals("zh", StringComparison.OrdinalIgnoreCase) && Names.TryGetValue(primary, out name)))
            return name;

        throw new ArgumentException(
            $"{option} '{code}' is not a language Index-Translate is asked for here. Known codes: {string.Join(", ", Names.Keys.Order(StringComparer.Ordinal))}.");
    }
}
