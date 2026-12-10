-- Schema step 0095: a band `junk cut --band` cuts off a page (SPEC "Junk decisions", Units and Decision commands). The
-- page's junk_offer row holds the band's edge and the row named; the scan makes the band from them. A page offer has
-- neither.
ALTER TABLE junk_offer
    ADD COLUMN band_where TEXT CHECK (band_where IN ('top', 'bottom')),
    ADD COLUMN band_at INTEGER CHECK (band_at > 0),
    ADD CONSTRAINT junk_offer_band CHECK ((band_where IS NULL) = (band_at IS NULL));
