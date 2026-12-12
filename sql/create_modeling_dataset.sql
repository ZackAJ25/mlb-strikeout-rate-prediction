-- Construct a future-season strikeout prediction dataset.
-- Match pitchers across consecutive MLB seasons.
-- Author: Zack Johnson

SELECT
    current.*,

    future.season AS target_season,
    future.batters_faced AS target_batters_faced,
    future.strikeouts AS target_strikeouts,
    future.k_rate AS target_k_rate

FROM pitching_seasons AS current

INNER JOIN pitching_seasons AS future
    ON current.player_id = future.player_id
    AND future.season = current.season + 1

WHERE current.batters_faced >= 200
    AND future.batters_faced >= 100

ORDER BY
    current.season,
    current.player_id;