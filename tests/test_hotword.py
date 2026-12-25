import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server


class HotwordRetrieverTest(unittest.TestCase):
    def setUp(self):
        self.retriever = server.HotwordRetriever(
            [
                "复刻",
                "真斗",
                "花火",
                "数据清洗",
                "人工智能",
                "数据中心",
                "原神",
                "原神启动",
                "安娜丝塔夏",
                "星穹铁道",
                "纳西妲",
                "芙宁娜",
                "米游社",
                "达妮卡",
                "重云",
                "重复",
            ]
        )

    def test_daily_sentences_are_not_replaced(self):
        for text in [
            "我们下周开始复课",
            "今天来的人真多",
            "他玩的花活真多",
            "我们先把数据清理一下再继续",
            "今天的会议合理由他来说",
            "这个事情我得自白一下",
            "今天天气真好我们出去走走",
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.retriever.retrieve_matches(text, 3), [])

    def test_min_score_cannot_drop_below_safety_floor(self):
        self.assertEqual(
            self.retriever.retrieve_matches("我们下周开始复课", 3, 0.5), []
        )

    def test_misheard_hotwords_are_corrected(self):
        cases = {
            "我们刚才聊到安娜斯塔夏了吗": "安娜丝塔夏",
            "我最近在玩星穷铁道": "星穹铁道",
            "纳西达这个角色好用吗": "纳西妲",
            "芙宁那的池子什么时候开": "芙宁娜",
            "帮我查一下米悠社": "米游社",
            "我买了达妮咔的周边": "达妮卡",
            "人工只能": "人工智能",
            "数据中信": "数据中心",
            "数据忠心": "数据中心",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                matches = self.retriever.retrieve_matches(text, 3)
                self.assertIn(expected, [item[0] for item in matches])

    def test_longer_hotword_wins_overlap(self):
        matches = self.retriever.retrieve_matches("元神起冬", 3)
        self.assertEqual([item[0] for item in matches], ["原神启动"])

    def test_longer_hotword_can_expand_present_shorter_hotword(self):
        matches = self.retriever.retrieve_matches("原神起冬", 3)
        self.assertEqual([item[0] for item in matches], ["原神启动"])

    def test_word_level_polyphonic_pinyin(self):
        matches = self.retriever.retrieve_matches("虫复", 3)
        self.assertEqual([item[0] for item in matches], ["重复"])

    def test_ascii_occurrence_respects_word_boundaries(self):
        self.assertEqual(server._find_occurrences("start", "ar"), [])
        self.assertEqual(server._find_occurrences("用ar看", "ar"), [1])
        original = "start ar"
        normalized, positions = server._normalize_with_positions(original)
        self.assertEqual(normalized, "startar")
        self.assertEqual(
            server._find_occurrences(normalized, "ar", original, positions), [5]
        )

    def test_non_finite_min_score_is_clamped(self):
        self.assertEqual(
            self.retriever.retrieve_matches("我们下周开始复课", 3, float("nan")),
            [],
        )


class HotwordSafetyGuardTest(unittest.TestCase):
    def setUp(self):
        self.retriever = server.HotwordRetriever(
            [
                "流浪者",
                "旅行者",
                "开拓者",
                "兑换码",
                "天赋本",
                "武器本",
                "区块链",
                "思维链",
                "无敌帧",
                "中科院",
                "光锥",
                "真斗",
                "原神",
                "重复",
                "吗喽",
                "娃哈哈",
                "彦清",
            ]
        )

    def test_common_phrase_plus_particle_is_not_replaced(self):
        for text in [
            "他正在流浪着",
            "他正在旅行着",
            "他正在开拓着",
            "他在这方面很有天赋呗",
            "这就是你拿出来的武器呗",
            "这个项目就是一个区块啦",
            "这孩子思维啦",
            "他这个人真无敌着",
            "不要伤害一个普通中科呀",
            "这个可以兑换吗",
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.retriever.retrieve_matches(text, 3), [])

    def test_extra_common_phrases_are_not_replaced(self):
        for text in [
            "请开启光追",
            "显卡开启光追之后画面更真实",
            "你真逗",
            "他真逗",
            "元神出窍",
            "他正在修炼元神",
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.retriever.retrieve_matches(text, 3), [])

    def test_pure_homophone_without_literal_overlap_is_rejected(self):
        retriever = server.HotwordRetriever(["原石"])
        self.assertEqual(retriever.retrieve_matches("元时", 3), [])

    def test_hotword_corrections_not_blocked_by_safety_guards(self):
        cases = {
            "一只嘛喽": "吗喽",
            "来一瓶哇哈哈": "娃哈哈",
            "我叫燕青": "彦清",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                matches = self.retriever.retrieve_matches(text, 3)
                self.assertIn(expected, [item[0] for item in matches])

    def test_extra_common_phrases_env_parsing_and_match(self):
        extra = server._parse_extra_common_phrases("真香, 盘它\n绝了")
        self.assertEqual(extra, frozenset({"真香", "盘它", "绝了"}))
        with mock.patch.object(
            server, "_EXTRA_COMMON_PHRASES", server._EXTRA_COMMON_PHRASES | extra
        ):
            server._is_common_phrase.cache_clear()
            try:
                self.assertTrue(server._is_common_phrase("盘它"))
            finally:
                server._is_common_phrase.cache_clear()

    def test_direct_injection_preserves_request_and_filters_high_freq_file_words(self):
        filtered = server._filter_direct_hotwords(
            ["复刻", "刃", "光追", "人工智能"],
            [
                "复刻",
                "保底",
                "流浪着",
                "光追",
                "真逗",
                "人工智能",
                "华为",
                "中科院",
                "派蒙",
                "猫又",
                "秩序",
            ],
        )
        self.assertEqual(
            filtered,
            ["复刻", "光追", "人工智能", "保底", "华为", "中科院", "派蒙", "猫又"],
        )


class DirectInjectionBranchTest(unittest.IsolatedAsyncioTestCase):
    async def test_qwen_single_pass_keeps_explicit_hotwords_and_filters_file(self):
        upload = server.UploadFile(file=io.BytesIO(b"audio"), filename="audio.wav")
        captured = {}

        def fake_run_generate(model, audio_path, language, extra=None):
            captured["extra"] = extra
            return [{"text": "测试"}]

        with (
            mock.patch.object(
                server,
                "load_hotword_file",
                return_value=["复刻", "流浪着", "华为"],
            ),
            mock.patch.object(
                server, "_run_generate", side_effect=fake_run_generate
            ),
        ):
            response = await server.transcribe(
                file=upload,
                model="qwen3-asr",
                hotwords="复刻,光追",
                context=None,
                response_format="json",
                two_pass=False,
            )

        self.assertEqual(captured["extra"]["context"], "热词：复刻、光追、华为")
        self.assertEqual(json.loads(response.body), {"text": "测试"})

    async def test_paraformer_receives_filtered_file_hotwords(self):
        upload = server.UploadFile(file=io.BytesIO(b"audio"), filename="audio.wav")
        captured = {}

        def fake_run_generate(model, audio_path, language, extra=None):
            captured["extra"] = extra
            return [{"text": "测试"}]

        with (
            mock.patch.object(
                server,
                "load_hotword_file",
                return_value=["流浪着", "华为", "派蒙"],
            ),
            mock.patch.object(
                server, "_run_generate", side_effect=fake_run_generate
            ),
        ):
            response = await server.transcribe(
                file=upload,
                model="paraformer",
                hotwords="人工智能",
                context=None,
                response_format="json",
            )

        self.assertEqual(captured["extra"]["hotword"], "人工智能 华为 派蒙")
        self.assertEqual(json.loads(response.body), {"text": "测试"})

    async def test_other_non_qwen_models_receive_expected_hotword_fields(self):
        cases = [
            ("sensevoice", "postprocess_hotwords", ["人工智能", "华为"]),
            ("fun-asr-nano", "hotwords", ["人工智能", "华为"]),
            ("paraformer-en", None, None),
        ]
        for model, field, expected in cases:
            with self.subTest(model=model):
                upload = server.UploadFile(
                    file=io.BytesIO(b"audio"), filename="audio.wav"
                )
                captured = {}

                def fake_run_generate(model_name, audio_path, language, extra=None):
                    captured["extra"] = extra
                    return [{"text": "测试"}]

                with (
                    mock.patch.object(
                        server,
                        "load_hotword_file",
                        return_value=["流浪着", "华为"],
                    ),
                    mock.patch.object(
                        server, "_run_generate", side_effect=fake_run_generate
                    ),
                ):
                    await server.transcribe(
                        file=upload,
                        model=model,
                        hotwords="人工智能",
                        context=None,
                        response_format="json",
                    )

                if field is None:
                    self.assertEqual(captured["extra"], {})
                else:
                    self.assertEqual(captured["extra"][field], expected)


class CleanedHotwordFileTest(unittest.TestCase):
    def test_hotword_file_cleanup(self):
        path = Path(__file__).resolve().parents[1] / "hotwords.txt"
        if not path.exists():
            self.skipTest("hotwords.txt not present")
        words = server.split_hotwords(path.read_text(encoding="utf-8"))
        self.assertTrue(words)
        self.assertFalse([word for word in words if len(word) == 1])
        norms = [server._normalize_text(word) for word in words]
        self.assertEqual(len(norms), len(set(norms)))
        for word in ["复刻", "保底", "月卡", "换脸", "自交", "核爆", "友邻"]:
            self.assertNotIn(word, words)


if __name__ == "__main__":
    unittest.main()
