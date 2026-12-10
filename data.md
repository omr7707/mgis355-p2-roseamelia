# Data note

**Source.** UCI Machine Learning Repository, Bank Marketing dataset (Moro, Cortez and Rita, 2014). https://archive.ics.uci.edu/dataset/222/bank+marketing

**License.** CC BY 4.0, so it can be used and shared with credit to the authors.

**How I got it.** Downloaded the zip from the UCI page, opened bank.zip inside it, and used bank-full.csv. It is saved in this repo as data/bank-full.csv. The other files in the zip (bank.csv, a 10% sample, and the bank-additional folder) are not used.

**Size.** 45,211 rows and 17 columns. Each row is one phone contact from a direct marketing campaign at a Portuguese bank, May 2008 to November 2010, in date order. There are no names, phone numbers or addresses in the file. 5,289 rows (11.7%) are "yes."

## Three problems the file hid

**1. Semicolons, not commas.** The file is separated by semicolons. pd.read_csv without sep reads all 17 columns as one long text column and does not raise an error. Fixed with sep=";".

**2. pdays uses −1 to mean never contacted.** 36,954 rows have pdays = −1. It is a code for a first time client, not a number of days. Left as is, the model would treat it as a real value one day below zero, and the average pdays drops from about 225 days to about 40. The same 36,954 rows have previous = 0 and poutcome "unknown," which confirms it is one group. Fixed by splitting it into never_contacted (1 or 0) and pdays_clean (real days, 0 for the never contacted group).

**3. "unknown" instead of blanks.** isnull() finds zero missing values, but four columns use the word "unknown" instead. job 288, education 1,857, contact 13,020, poutcome 36,959. I kept "unknown" as its own category instead of dropping rows. Dropping them would remove most of the file because of poutcome, and the contact "unknown" group turned out to be where the model is weakest, which is worth knowing on its own.

**Also checked.** No duplicate rows. The duration column is in the file but is left out of the model because it is only known after the call ends (see the model card and verification log).
