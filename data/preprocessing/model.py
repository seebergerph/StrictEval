from collections import namedtuple

TextFields = ["doc_id", "wnd_id", "text", "tokens", "events", "entities", "images", "negative_events", "language"]
TextInstance = namedtuple("TextInstance", field_names=TextFields, defaults=[None] * len(TextFields))

ImageFields = ["doc_id", "wnd_id", "image", "events", "objects", "texts", "negative_events", "language"]
ImageInstance = namedtuple("ImageInstance", field_names=ImageFields, defaults=[None] * len(ImageFields))