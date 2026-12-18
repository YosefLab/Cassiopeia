"""Tests for pp.run and the cassiopeia-preprocess command line."""

import pandas as pd
import pytest
import yaml

import cassiopeia as cas
from cassiopeia.preprocess import cli


def test_run_from_fastq(sim_factory, tmp_path):
    sim = sim_factory("petracer", "single")
    cfg = {
        "construct": "petracer",
        "input": {"fastq": sim.fastqs, "layout": "10xv3", "whitelist": sim.whitelist},
        "output": {"dir": tmp_path / "out", "name": "s1", "plots": True},  # Path is fine
        "threads": 2,
        "call_alleles": {"min_reads_per_umi": 1},
        "filter_alleles": {"min_umi_per_allele": 2},
        "filter_cells": {"min_umi": 5},
    }
    df = cas.pp.run(cfg)
    out = tmp_path / "out"
    assert (out / "s1.aligned.bam").exists() and (out / "s1.cells.csv").exists()
    assert not list(out.glob("*.h5td"))
    assert {p.name for p in (out / "qc").iterdir()} >= {
        "align.png",
        "call_alleles.png",
        "filter_alleles.png",
        "filter_cells.png",
        "filter_cells_coverage.png",
        "filter_doublets.png",
    }
    assert "call_clones.png" not in {p.name for p in (out / "qc").iterdir()}
    # the pipeline ends at the allele table (UMIs collapsed into alleles), saved as parquet
    alleles = cas.pp.read_alleles(out / "s1.alleles.parquet")
    assert alleles.shape == df.shape and alleles.attrs["qc_params"] == df.attrs["qc_params"]
    assert (alleles["pass"].to_numpy() == df["pass"].to_numpy()).all()
    assert "n_umis" in alleles.columns and "UMI" not in alleles.columns
    assert "clone" not in alleles.columns and "pass_doublet" in alleles.columns
    tdata = cas.pp.alleles_to_characters(alleles)
    assert tdata.n_obs > 0.7 * (~sim.cells["doublet"]).sum()


def test_run_from_bam_yaml(sim_factory, tmp_path):
    sim = sim_factory("weissman", "single")
    cfg = {
        "construct": "weissman",
        "input": {"bam": sim.bam},
        "output": {"dir": str(tmp_path / "out"), "plots": False},
        "call_alleles": {"min_reads_per_umi": 1},
        "filter_alleles": {"min_allele_frac": 0.2, "allow_allele_conflicts": True},
        "filter_cells": {"min_umi": 5},
        "filter_integrations": {"max_conflict": 1.0},
        "filter_doublets": False,
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    cas.pp.run(path)
    df = cas.pp.read_alleles(tmp_path / "out" / "weissman.alleles.parquet")
    assert "pass_doublet" not in df.columns
    # conflicting alleles are kept, so the characters have ambiguous states
    tdata = cas.pp.alleles_to_characters(df, allow_ambiguous=True, mapping="int")
    chars = tdata.obsm["characters"]
    assert chars.shape[1] > 0 and chars.map(lambda v: isinstance(v, tuple)).to_numpy().any()


def test_config_errors():
    with pytest.raises(Exception, match="construct"):
        cas.pp.run({"input": {"bam": "x.bam"}})
    with pytest.raises(Exception, match="fastq"):
        cas.pp.run({"construct": "weissman", "input": {}})
    with pytest.raises(Exception, match="Unknown config keys"):
        cas.pp.run({"construct": "weissman", "input": {"bam": "x"}, "typo_step": {}})
    with pytest.raises(Exception, match="ends at the allele table"):
        cas.pp.run({"construct": "weissman", "input": {"bam": "x"}, "alleles_to_characters": {}})


def test_cli(sim_factory, tmp_path, capsys):
    assert cli.main(["presets"]) == 0
    assert "petracer" in capsys.readouterr().out
    assert cli.main(["example-config"]) == 0
    example = yaml.safe_load(capsys.readouterr().out)
    assert example["construct"] == "petracer" and example["call_clones"] is False
    assert cli.main(["build-reference", "gestalt", str(tmp_path / "ref")]) == 0
    assert (tmp_path / "ref" / "gestalt.fa").exists()
    sim = sim_factory("weissman", "clean")
    assert (
        cli.main(["align", *sim.fastqs, "-o", str(tmp_path / "a.bam"), "-c", "weissman", "-t", "2"])
        == 0
    )
    assert (
        cli.main(
            [
                "call-alleles",
                str(tmp_path / "a.bam"),
                "-o",
                str(tmp_path / "m.parquet"),
                "-c",
                "weissman",
            ]
        )
        == 0
    )
    assert (tmp_path / "m.parquet").exists()


def _halves(sim):
    cells = sorted(sim.cells["cellBC_10x"])
    return cells[::2], cells[1::2]


def _keyed(df):
    """The allele table indexed by (cell, intBC, sites), for comparing runs."""
    sites = df.attrs["sites"]
    keys = ["cellBC", "intBC", *sites]
    out = df.assign(**{k: df[k].astype(str) for k in keys}).set_index(keys).sort_index()
    return out[[c for c in out.columns if c.startswith("pass") or c == "allele_frac"]]


def test_run_captures(sim_factory, tmp_path):
    """Splitting the cells into captures gives the same result as one capture."""
    sim = sim_factory("weissman", "single")
    a, b = _halves(sim)
    common = {
        "construct": "weissman",
        "threads": 2,
        "call_alleles": {"min_reads_per_umi": 1},
        "filter_cells": {"min_umi": 5},
    }
    single = cas.pp.run(
        {
            **common,
            "input": {"bam": sim.bam, "cells": a + b},
            "output": {"dir": tmp_path / "single", "plots": False},
        }
    )
    cfg = {
        **common,
        "input": {
            "contigs": "auto",  # shared default
            "captures": {
                "capA": {"bam": sim.bam, "cells": a},
                "capB": {"bam": sim.bam, "cells": b},
            },
        },
        "output": {"dir": str(tmp_path / "multi"), "name": "s1", "plots": True},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    df = cas.pp.run(path)
    out = tmp_path / "multi"
    assert {p.name for p in (out / "qc").iterdir()} >= {"capA", "capB", "filter_cells.png"}
    assert (out / "qc" / "capA" / "call_alleles.png").exists()
    assert set(df["sample"].unique()) == {"capA", "capB"}
    assert df["cellBC"].astype(str).str.match(r"^cap[AB]_").all()
    assert isinstance(df["cellBC"].dtype, pd.CategoricalDtype)
    assert set(df.attrs["samples"]) == {"capA", "capB"}
    # same rows and flags as the single run, with the capture name added to the cells
    assert single["pass"].sum() > 100 and (~single["pass"]).any()
    renamed = df.assign(cellBC=df["cellBC"].astype(str).str.split("_", n=1).str[1])
    pd.testing.assert_frame_equal(_keyed(renamed), _keyed(single), check_dtype=False)
    cells = pd.read_csv(out / "s1.cells.csv", index_col=0)
    assert "sample" in cells.columns
    saved = cas.pp.read_alleles(out / "s1.alleles.parquet")
    assert saved.attrs["samples"]["capA"]["qc_params"]["min_reads_per_umi"] == 1


def test_run_captures_fastq(sim_factory, tmp_path):
    sim = sim_factory("petracer", "single")
    df = cas.pp.run(
        {
            "construct": "petracer",
            "input": {
                "layout": "10xv3",
                "whitelist": sim.whitelist,
                "cell_names": "{cellBC}_{sample}",
                "captures": {"1": {"fastq": sim.fastqs}, "2": {"bam": sim.bam}},
            },
            "output": {"dir": tmp_path / "out", "name": "s1", "plots": False},
            "threads": 2,
            "call_alleles": {"min_reads_per_umi": 1},
            "filter_cells": {"min_umi": 5},
        }
    )
    assert (tmp_path / "out" / "s1.1.aligned.bam").exists()
    assert not (tmp_path / "out" / "s1.2.aligned.bam").exists()
    assert set(df["sample"].astype(str)) == {"1", "2"}
    assert df["cellBC"].astype(str).str.endswith(("_1", "_2")).all()


def test_captures_config_errors():
    base = {"construct": "weissman"}
    bad = [
        ({"captures": {"a": {"bam": "x"}}, "bam": "y"}, "replaces"),
        ({"captures": {}}, "must map"),
        ({"captures": {"a/b": {"bam": "x"}}}, "Capture name"),
        ({"captures": {"a": {"bam": "x", "typo": 1}}}, "Unknown keys for capture"),
        ({"captures": {"a": {"layout": "10xv3"}}}, "needs `fastq` or `bam`"),
        ({"captures": {"a": {"bam": "x"}}, "cell_names": "{cellBC}"}, "cell_names"),
        ({"bam": "x", "cell_names": "{sample}_{cellBC}"}, "only used with"),
    ]
    for inp, match in bad:
        with pytest.raises(Exception, match=match):
            cas.pp.run({**base, "input": inp})
    with pytest.raises(Exception, match="output_bam"):
        cas.pp.run(
            {
                **base,
                "input": {"captures": {"a": {"fastq": ["r1", "r2"]}}},
                "align": {"output_bam": "x.bam"},
            }
        )
