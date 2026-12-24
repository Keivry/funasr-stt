import sys
import unittest
from pathlib import Path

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
