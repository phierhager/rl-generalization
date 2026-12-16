# How much untried action space can an interval check certify?

Consider 65 ordered actions. The offline log contains positive outcomes at the two endpoints. An admissible adverse world has a contiguous gap of harmful actions of at least a declared width. All other actions give positive gain over fallback. Two worlds can agree on the offline log while disagreeing about an action in the middle. Each additional check is protected, and a harmful check withdraws the interval certificate. This reduced experiment computes the reliable displacement frontier after an all-positive set of checks. [Enumeration and experiment design](wide_transfer/offline_gap_certificate.py)

An unqueried action is certifiable exactly when the run of consecutive unqueried actions containing it is shorter than the minimum gap width. Any larger run allows a compatible harmful gap containing that action. This characterization covers any harmful gap with the stated lower width bound. The simulation also reports the fraction of adverse gaps detected when their width equals the minimum and their starts are uniform.

The sequence of queries that maximizes certified unqueried mass on the positive branch is an exact dynamic program. Between successive positive query sites, add the deployment weight of interior points when their count is below the minimum harmful width. Otherwise that interval contributes zero novel certified mass. Optimize the sum over successive sites and the number of checks. Using fewer checks can preserve more unqueried actions once all intervals are certified.

| Minimum harmful width of eight actions | Maximum checks | Certified unqueried mass | Detected minimum-width gaps |
| --- | ---: | ---: | ---: |
| Targeted, uniform action weights | 4 | 44.44% | 57.14% |
| Random, uniform action weights | 4 | 10.69% | 42.33% |
| Targeted, uniform action weights | 8 | 88.89% | 100.00% |
| Random, uniform action weights | 8 | 27.61% | 68.27% |
| Targeted, center-weighted actions | 4 | 63.73% | 57.14% |
| Random, center-weighted actions | 4 | 7.59% | 43.23% |

The eight-check targeted design uses seven checks. Random rows average 512 schedules. Exact enumeration of every compatible gap and queried subset in smaller problems agreed with all computed certificate sets and 80 optimal plans. If the admissible width can be a single action, any unqueried action can conceal a harmful outcome, and its positive gain remains uncertifiable. The finite grid says which additional evidence distinguishes gain-reversing alternatives under a stated local assumption. An application still needs evidence for its minimum harmful width. [All frontier and detection values](wide_transfer/offline-gap-certificate-dec14.csv)
