from enum import IntEnum


class classproperty:
    """Read-only property of a class (the @classmethod @property chain is deprecated since Python 3.11)."""

    def __init__(self, fget):
        self.fget = fget

    def __get__(self, instance, owner):
        return self.fget(owner)


class BoundingBoxIndex(IntEnum):
    """Intenum of bounding boxes in logs."""

    _X = 0
    _Y = 1
    _Z = 2
    _LENGTH = 3
    _WIDTH = 4
    _HEIGHT = 5
    _HEADING = 6

    @classproperty
    def X(cls):
        return cls._X

    @classproperty
    def Y(cls):
        return cls._Y

    @classproperty
    def LENGTH(cls):
        return cls._LENGTH

    @classproperty
    def WIDTH(cls):
        return cls._WIDTH

    @classproperty
    def HEADING(cls):
        return cls._HEADING
