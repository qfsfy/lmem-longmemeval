"""Bounded Mandarin list references. A measure word alone cannot verify a topic."""

import re
import unicodedata

# These are noun classes, not entities. For the more specific classifiers,
# require agreement with the indexed list's own topic or verified titles.
# Keep unrelated readings of the same classifier (e.g. restaurants and
# hotels) apart when the user actually says which noun they mean.
_CLASSES = {
    "家": (
        "住宿 住处 酒店 民宿 客栈 旅馆 旅店 宾馆 青旅 公寓 旅舍 旅宿 hotel hostel",
        "餐饮 餐馆 餐厅 饭店 饭馆 小吃 咖啡馆 茶馆 食堂 restaurant cafe",
        "商家 商店 店铺 门店 书店 超市 药店 shop store",
        "企业 公司 机构 工作室 company",
        "医院 诊所 hospital clinic",
    ),
    "本": ("书 图书 读物 小说 著作 教材 画册 杂志 书籍 漫画 书单 书目 新书 旧书 丛书 绘本 文集 名著 book novel magazine",),
    "部": ("电影 影片 作品 剧集 电视剧 动画 纪录片 片子 film movie series",
          "手机 电话 phone"),
    "门": ("课程 课 科目 学科 外语 语言 course class",),
    "台": ("设备 电脑 笔记本 机器 相机 电视 显示器 手机 投影仪 主机 家电 打印机 平板 camera laptop computer monitor",),
    "辆": ("车 汽车 轿车 单车 自行车 新车 卡车 摩托车 car vehicle bike",),
    "套": ("房 房子 住宅 公寓 户型 房源 住房 apartment house", "套装 服装 方案 套餐 教材 装备"),
    "件": ("衣 衣服 服装 外套 衬衫 上衣 裙子 外衣 衣物 clothing jacket shirt", "商品 行李 包裹"),
    "首": ("音乐 乐曲 歌 歌曲 曲子 曲目 歌单 song track", "诗 古诗 诗歌 poem"),
    "间": ("房 房间 客房 屋子 卧室 教室 会议室 room",),
    "所": ("学校 大学 学院 高校 中学 小学 学府 school university college",),
    "双": ("鞋 靴 袜 手套 shoes boots socks",),
    "张": ("票 门票 车票 机票 票务 ticket", "照片 图片 海报 图像 相片 photo image", "桌子 桌 床"),
}
_NOUNS = {unit: tuple(tuple(words.split()) for words in groups) for unit, groups in _CLASSES.items()}
UNITS = "项条个种款" + "".join(_CLASSES)
# Only match the complete classifier, not a prefix of 部分, 本身, 家人 etc.
# A classifier stands alone (第二本) or introduces its own noun (第二本书).
_END = (r"(?=$|[\s，,。.!！?？、/和或及与的呢吧啊吗么]|是|有|能|要|可|多少|几|怎么|适合|包含|"
        r"分别|比较|哪|各|叫|比|更|贵|便宜|值得|订了|买了|购买了|选了|选择了|预订了|预定了)")


def _form(unit, groups):
    nouns = sorted((w for group in groups for w in group if not w.isascii()), key=len, reverse=True)
    return unit + "(?:" + "|".join(nouns) + ")?"


_CLASSIFIED = "(?:" + "|".join(_form(k, g) for k, g in _NOUNS.items()) + ")" + _END
ORDINAL = r"(?:第\s*([一二三四五六七八九十]|\d{1,3})|最后一)\s*"
POSITION = ORDINAL + r"(?:[项条个种款]|" + _CLASSIFIED + ")"
_SPECIFIC = re.compile(ORDINAL + "(" + _CLASSIFIED + ")")
_POSITION = re.compile(POSITION)


def position(value: str) -> bool:
    return bool(_POSITION.fullmatch(unicodedata.normalize("NFKC", value)))


def specific(value: str) -> bool:
    return bool(_SPECIFIC.fullmatch(unicodedata.normalize("NFKC", value)))


_LIST_SUFFIX = re.compile(
    r"(?:\s+(?:recommendations?|suggestions?|options?|picks?|lists?)|推荐|备选|清单|列表|选项|排行)$")


def _matches(topic, group):
    # A category can be the head of a list title, or modify the list
    # itself. A modifier of a different noun does not identify the items.
    head = _LIST_SUFFIX.sub("", topic.strip(" \t:：")).strip()
    if re.search(r"\b(?:and|or)\b|[&、/]", head):
        return False  # A joint heading alone cannot establish a uniform list.
    for word in group:
        if word.isascii():
            if re.search(rf"(?<![a-z0-9]){word}s?$", head):
                return True
        elif word == head or len(word) > 1 and head.endswith(word):
            return True
    return False


def compatible(text: str, focus: str, titles) -> bool:
    """Require matching topic or unanimous titles. Ignore unrelated item details."""
    for ref in _SPECIFIC.finditer(unicodedata.normalize("NFKC", text)):
        unit, noun = ref[2][0], ref[2][1:]
        names = [s.casefold() for s in titles if s]
        groups = _NOUNS[unit]
        # Never pick a hotel from a mixed list of hotels and restaurants.
        found = [g for g in groups if _matches(focus.casefold(), g) or any(_matches(s, g) for s in names)]
        if len(found) != 1:
            return False
        group, = found
        if noun and noun not in group:
            return False
        if not _matches(focus.casefold(), group) and not (names and all(_matches(s, group) for s in names)):
            return False
    return True
