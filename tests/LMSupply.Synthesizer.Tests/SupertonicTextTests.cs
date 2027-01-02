using System.Text;
using AwesomeAssertions;
using LMSupply.Synthesizer.Core.Supertonic;

namespace LMSupply.Synthesizer.Tests;

/// <summary>What the multilingual voice is given for a text: the pieces, the words for figures, and the ids.</summary>
public class SupertonicTextTests
{
    // As the model's own table does: an id for ASCII, conjoining jamo, kana and some marks, none for composed syllables,
    // one-character fractions or anything past the basic plane. The id is the code point, so a test can read it back.
    private static readonly SupertonicText Text = new([.. Enumerable.Range(0, 65536).Select(c =>
        c is (>= 0x20 and < 0x7F) or (>= 0x300 and < 0x370) or (>= 0x1100 and < 0x1200) or (>= 0x3040 and < 0x3100) or 0x3002 ? c : -1)]);

    private static string Piece(string text, string language) => Text.Read(text, language).Sentences.Should().ContainSingle().Which;

    private static string Said(string piece, string language) =>
        string.Concat(Text.Encode(piece, language, out _).Select(id => (char)id)).Normalize(NormalizationForm.FormC);

    [Theory]
    [InlineData("1일 3회, 1회 30mg을 식후 30분에 복용합니다.", "일일 삼회, 일회 삼십밀리그램을 식후 삼십분에 복용합니다.")]
    [InlineData("만 15세 이상은 1/2정입니다.", "만 십오세 이상은 이분의 일정입니다.")]
    [InlineData("총 16명입니다.", "총 십육명입니다.")]
    [InlineData("6월 3일과 10월 16일입니다.", "유월 삼일과 시월 십육일입니다.")]
    [InlineData("16월, 6개월.", "십육월, 육개월.")]
    [InlineData("영하 -3.5도입니다.", "영하 마이너스삼점오도입니다.")]
    [InlineData("전화는 02-1234-0678입니다.", "전화는 영이 천이백삼십사 영육칠팔입니다.")]
    [InlineData("CT와 Tylenol과 iPhone입니다.", "씨티와 Tylenol과 iPhone입니다.")]
    public void KoreanFiguresAreWrittenOut_AndWordsInLatinLettersStay(string text, string expected) =>
        Piece(text, "ko").Should().Be(expected);

    [Fact]
    public void EnglishUnitsAreWrittenOut() =>
        Piece("Take 1/2 tablet under 50 kg.", "en").Should().Be("Take a half tablet under 50 kilograms.");

    [Fact]
    public void APieceIsTaggedWithItsLanguage_AndClosedByAMark()
    {
        Said("안녕하세요", "ko").Should().Be("<ko>안녕하세요.</ko>");
        Said("Hello!", "en").Should().Be("<en>Hello!</en>");
        Said("“Hello” — [x]", "na").Should().NotContain("“");
    }

    [Fact]
    public void WhatTheModelHasNoIdFor_IsReported_NotEncoded()
    {
        var read = Text.Read("하나 😀漢. 둘.", "ko");

        read.Sentences.Should().Equal("하나. 둘.");
        read.Unread.Should().Equal("😀漢");
        Text.Encode("가😀", "ko", out var unknown).Should().NotContain(-1);
        unknown.Should().Be("😀");
    }

    [Theory]
    [InlineData("")]
    [InlineData("  ")]
    [InlineData("...")]
    [InlineData("😀")]
    public void NothingToSay_IsNoPiece(string text)
    {
        Text.Read(text, "ko").Sentences.Should().BeEmpty();
        Text.Encode(text, "ko", out _).Should().BeEmpty();
    }

    [Theory]
    [InlineData("ko", 120)]
    [InlineData("en", 300)]
    public void PiecesStayWithinTheModelsLength_AndLoseNothing(string language, int max)
    {
        var word = language == "ko" ? "가나다 " : "abcd ";
        var text = string.Concat(Enumerable.Repeat(word, 200)).Trim() + ". " + new string(word[0], 700) + ".";

        var pieces = Text.Read(text, language).Sentences;

        pieces.Should().OnlyContain(p => p.Length <= max && p.Length > 0);
        string.Concat(pieces).Replace(" ", "").Should().Be(text.Replace(" ", ""));
    }

    [Fact]
    public void ShortSentencesAreSaidTogether_LinesApart_AndAbbreviationsHold()
    {
        Text.Read("하나. 둘.\n셋.", "ko").Sentences.Should().Equal("하나. 둘.", "셋.");
        var filler = new string('a', 290);
        Text.Read($"{filler} Dr. Kim paid 3.5 now. Next one.", "en").Sentences.Should().HaveCountGreaterThan(1);
        Text.Read("Dr. Kim came.", "en").Sentences.Should().Equal("Dr. Kim came.");
    }

    [Theory]
    [InlineData(null, "안녕", "ko")]
    [InlineData(null, "こんにちは", "ja")]
    [InlineData(null, "Hello", "na")]
    [InlineData("en-US", "안녕", "en")]
    [InlineData("KO", "hello", "ko")]
    public void TheLanguageIsTheOneNamed_OrTheOneTheScriptTells(string? named, string text, string expected) =>
        SupertonicText.ResolveLanguage(named, text).Should().Be(expected);

    [Fact]
    public void ALanguageTheVoiceDoesNotSpeak_IsRefused()
    {
        var act = () => SupertonicText.ResolveLanguage("zh", "你好");
        act.Should().Throw<NotSupportedException>().WithMessage("*'zh'*");
    }
}
