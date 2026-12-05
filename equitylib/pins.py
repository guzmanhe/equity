"""Pinned revisions of the upstream sources, so a rebuild fetches exactly the data the cached dataset was built from.

To move to newer upstream data run ``python scripts/download_data.py --latest``: it resolves the current revisions,
downloads them and prints the lines to paste here. Then rebuild (``python run_all.py --refresh``) and commit the new
``data/equity_dataset.csv.gz``.
"""
FGEVAL_REV = "7d374b82ccf47d93d0a57850d10522aa7f68f3ff"            # African-Languages-Lab/fgeval-main-2026-11
BOUQUET_REV = "95aa81be001303427b8b1561b199d2d9b9338ab1"           # facebook/bouquet (Space)
TOKEN_COST_EQUITY_REV = "71c562921697c471dd4de56d71554c1f671815ff"  # clear-coalition-ai/token-cost-equity

SHA256: dict[str, str] = {   # relative path under data/raw -> sha256 of the file at the pinned revision
    "bouquet/claude-4-6-sonnet/scores.csv": "5467c3d2df861db742138b5432a0b4f56fa2cd79e5964ae481d918bf7cb35484",
    "bouquet/gemini-3-1-flash-lite/scores.csv": "106e5cebe1014749cf81e11b702749d24e14c65d2e493cfc75f918dc150a5995",
    "bouquet/gemini-3-1-pro-preview/scores.csv": "b475087d96df37cc207f18c7809686411d4fed0097131e17e1f353e9365193cc",
    "bouquet/gemini-3-5-flash/scores.csv": "68d90120031c9dd5a56e5ce742a06675705bf7501875024ed31703ed43a4b6c4",
    "bouquet/gemini-4-argon__default/scores.csv": "6f975caef4cf80c5fdb185270223d3b1bb3ac65c1792aed9d20dbecb5b6a9f46",
    "bouquet/gemini-4-hydrogen__default/scores.csv": "31a76d85f49bf16cfda9c8a6a63c33a6e818dba9c0646d73bec09d18b9eee3f7",
    "bouquet/gemini-4-neon__default/scores.csv": "c179458cf3a9c0b2103f0c1fdb65551a7cc845e0062b66c2b3700f8eca538a41",
    "bouquet/gpt-5-5/scores.csv": "58ae3e782d92731f168147f6363d9fb134d169fa68d3e22c1552f7f161b3ca76",
    "bouquet/gpt-6-1-sol__default/scores.csv": "e022aa01b0fc9e3aae47038b33e3807e822493a00d95daa5d09516e346260fbe",
    "bouquet/muse-wonder-1.0__default/scores.csv": "e3628ae86b8f744bcc603320514caa45e82d1e355c9f2ba4e8b8740bc6e12bcc",
    "github/flores200_token_counts_langinfo.csv": "e43c3b3d72a169d0da4c0825726d1925c677b0ec5bb46f5d2a4834151cc0de44",
    "github/gini_flores200.csv": "cf3051aa0459de0361ea31e57cd34daf1b20fdb9bcb8ec6775f4db8cff57f53d",
    "github/ratio_flores200.csv": "676770f2a1be1fff4fa4c5ba5863fc247e29e8c9d9fbe42a2aca40724010d7e2",
    "hf/cost_quality_flores.csv": "fb5911e24e3bbd36c64d6a61e131a9f3cb518501993a4b1fa64f1fdc726c16fc",
    "hf/direction_languages.csv": "255dc63e6989d6a38c83be1a7df4fe67c0e943bafdc72584808939a05ea89cd5",
    "hf/mc_by_language.csv": "e0db0e1b858592e0c9898ecbf46611a575cb4b8bf44e4ee26998ef2f801de1b9",
    "hf/mt_by_direction.csv": "84fd52030ba562794ec9c53e74f0a565891e0ca97e0a9e872ae1db3d86757666",
    "hf/output_features.parquet": "bb8eff31cf09c3c5c8ad5d9419372d00fb39427387faedbf601708b6fd388145",
    "hf/resource_cliff.csv": "1ab9a52f1cfedae102baa4bc0b945f20ebbf54c3c698f135b0af3568eb3e8d7b",
}
