"""Binding of static roles from an admitted menu."""


def assignments(ballot):
    d = ballot["choices"]
    return dict(P=d["F"], F=d["F"], A=d["A"], M=d["F"], W=d["W"], R=d["W"], G=d["C"], C=d["C"])
