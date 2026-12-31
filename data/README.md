# Data acquisition and provenance

Third-party session archives are not redistributed in this package. The scripts
expect the following public inputs.

## Workplace-Norms

Place `station_data_dataverse.csv` in `../EV_DATA_CODE_R1_data/` relative to the repository root. The primary source is the
Harvard Dataverse deposit *High-Resolution Electric Vehicle Charging Data from a
Workplace Setting* (DOI `10.7910/DVN/QF1PMO`; CC0 1.0). The copy audited from the
authors' [source repository](https://github.com/Kaustubh-77/EV_Energy-Consumption-Using-Predictive-Modelling)
is available as a [direct CSV download](https://raw.githubusercontent.com/Kaustubh-77/EV_Energy-Consumption-Using-Predictive-Modelling/refs/heads/main/station_data_dataverse.csv).
Its SHA-256 is:

`8b5f3655a24c586bb68ed79900201e7cbc50ffb68499fbbcce7cf382e3c376c1`

The Dataverse file identifier is 3998649 and its deposited MD5 is
`4dd55954d86ea25f21367d9e8d4f379c`. The loader corrects only the malformed
century digits in released 2014–2015 timestamps and verifies that timestamp
differences agree with the released duration to within one minute.

## ACN-Data static snapshot

Acquire the public static snapshot under the provider's current terms. From the repository root, clone and check out the pinned commit.

```bash
git clone --no-checkout https://github.com/tongxin-li/ACN-Data-Static.git ../EV_DATA_CODE_R1_data/ACN-Data-Static
git -C ../EV_DATA_CODE_R1_data/ACN-Data-Static checkout --detach abb7cf15cc7108913e965d4375cc7270d532b65f
```

Use the first command in the [numerical workflow](../README.md#reproduce-the-numerical-results)
to generate the ACN summary. For the snapshot audited on 19 August 2026, the extractor emitted 56,143 raw
session summaries and retained 49,554 Level-2 sessions after the stated physical
screening rules. The derived CSV SHA-256 was:

`32e3cbbc3cc6b5ca0207047c41e28f412c3455b14ef7e1862043f6cb7e07ebcc`

The reference ACN checksum uses LF line endings. On Windows, normalise CRLF to
LF for the checksum comparison. The run manifest records the hash of the file
actually read. Follow the ACN terms and retain the input and run manifest for
each replication.
