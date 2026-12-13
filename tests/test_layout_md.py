from zerocloud.parsing.layout_md import Box, boxes_to_markdown, markdown_tables


def test_two_row_grid_becomes_table_and_title_stays_text():
    boxes = [
        Box(0, 0, 100, 10, "Title line"),
        Box(0, 20, 30, 30, "Name"), Box(60, 20, 90, 30, "Age"),
        Box(0, 40, 30, 50, "Rahim"), Box(60, 40, 80, 50, "42"),
    ]
    md = boxes_to_markdown(boxes)
    assert md.splitlines()[0] == "Title line"
    tables = markdown_tables(md)
    assert len(tables) == 1
    assert tables[0].splitlines()[0] == "| Name | Age |"
    assert tables[0].splitlines()[2] == "| Rahim | 42 |"


def test_adjacent_words_merge_into_one_cell():
    boxes = [Box(0, 0, 20, 10, "পদের"), Box(22, 0, 40, 10, "নাম"), Box(90, 0, 120, 10, "সংখ্যা"),
             Box(0, 20, 20, 30, "ক"), Box(90, 20, 100, 30, "২")]
    assert markdown_tables(boxes_to_markdown(boxes))[0].splitlines()[0] == "| পদের নাম | সংখ্যা |"


def test_empty_input():
    assert boxes_to_markdown([]) == ""
