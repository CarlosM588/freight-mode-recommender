# Freight Mode Recommender

Tell it about a shipment, and it shows how the U.S. freight market actually moves freight like yours. It is built on real shipment records from the 2017 Commodity Flow Survey, so the recommendation reflects what shippers really do, not a rule of thumb.

No install, no account, no backend. One HTML file that runs in any browser.

## What it does

Enter the shipment distance, weight, and product type, then flag whether it is hazmat, an export, or temperature controlled. The tool returns:

- the recommended mode and a confidence level
- a bar chart of the full mode mix for shipments like yours, across Truck, Rail, Air, Parcel, Intermodal, and Other
- advisories layered on top for hazmat, export, and refrigerated freight
- a stat strip with the underlying numbers

## How it works

The recommendation is the survey-weighted mode mix for real shipments that fall in your distance, weight, and product bucket. The hazmat, export, and temperature notes are domain advisories added on top of that data.

## Data

- Based on the U.S. Census Bureau and Bureau of Transportation Statistics 2017 Commodity Flow Survey
- Product types use the survey's SCTG commodity categories

## Run it

Open `index.html` in any browser. That is the whole app.

## Note

This is a prototype. It tells you how the market typically ships freight like yours, which is a strong starting point, not a guaranteed best choice for one specific load.

## Tech

Plain HTML, CSS, and vanilla JavaScript, with the survey data embedded in the page.
